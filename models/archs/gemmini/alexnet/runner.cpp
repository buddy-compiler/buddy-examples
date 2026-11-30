#include <buddy/runtime/core/InferenceRunner.h>
#include <buddy/runtime/core/ModelManifest.h>
//===- buddy-resnet-main.cpp ----------------------------------------------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#include "resources.h"
#include "testutils.h"
#include <algorithm>
#include <buddy/Core/Container.h>
#include <buddy/DIP/DIP.h>
#include <buddy/DIP/ImgContainer.h>
#include <cmath>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

// Declare the resnet C interface.
// The parameters are grouped by type: FP32, INT32 biases, INT8 weights.
extern "C" void _mlir_ciface_forward(MemRef<float, 2> *output,
                                     MemRef<float, 1> *parameters,
                                     MemRef<int32_t, 1> *quantizedBias,
                                     MemRef<int8_t, 1> *quantizedWeights,
                                     MemRef<float, 4> *input);

template <typename T> MemRef<T, 1> loadBinary(const std::string &path) {
  std::cout << "\033[34;1m[Log] \033[0mLoading " << path << std::endl;
  const auto loadStart = read_time_ns();
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  input.exceptions(std::ios::failbit | std::ios::badbit);
  const size_t bytes = input.tellg();
  if (bytes % sizeof(T))
    throw std::runtime_error("invalid tensor byte count: " + path);
  MemRef<T, 1> tensor(std::vector<size_t>{bytes / sizeof(T)});
  input.seekg(0);
  input.read(reinterpret_cast<char *>(tensor.getData()), bytes);
  const double loadTime = (read_time_ns() - loadStart) * 1e-9;
  std::cout << "\033[34;1m[Log] \033[0mLoad time: " << loadTime << "s"
            << std::endl;
  return tensor;
}

// The mapping owns the DDR view. The MemRef passes the aligned data pointer to
// MLIR and leaves its allocation pointer null.
template <typename T> class MappedWeight : public MemRef<T, 1> {
  resources::Mapping mapping;

public:
  MappedWeight(const std::string &path, size_t bytes)
      : MemRef<T, 1>(std::vector<size_t>{bytes / sizeof(T)}, false, 0),
        mapping(path, bytes, 64) {
    if (bytes % sizeof(T))
      throw std::runtime_error("invalid tensor byte count: " + path);
    this->aligned = static_cast<T *>(mapping.data());
  }
};

static uint64_t infer(const buddy::runtime::ModelManifest &manifest,
                      MemRef<float, 2> &output, MemRef<float, 4> &input) {
  const auto &paths = manifest.weightPaths;
  auto forward = [&](auto &parameters, auto &biases, auto &weights) {
    const auto start = read_counter();
    _mlir_ciface_forward(&output, &parameters, &biases, &weights, &input);
    return read_counter() - start;
  };
  const auto image = manifest.moduleAttrs.find("image_base");
  if (image != manifest.moduleAttrs.end()) {
    resources::configure(std::stoull(image->second, nullptr, 0));
    const auto &files = resources::image.files;
    MappedWeight<float> parameters(paths.at(0), files.at(paths.at(0)).bytes);
    MappedWeight<int32_t> biases(paths.at(1), files.at(paths.at(1)).bytes);
    MappedWeight<int8_t> weights(paths.at(2), files.at(paths.at(2)).bytes);
    return forward(parameters, biases, weights);
  }
  auto parameters = loadBinary<float>(paths.at(0));
  auto biases = loadBinary<int32_t>(paths.at(1));
  auto weights = loadBinary<int8_t>(paths.at(2));
  return forward(parameters, biases, weights);
}

// Softmax function.
void softmax(float *input, size_t size) {
  size_t i;
  float max_value = -INFINITY;
  double sum = 0.0;
  // Find the maximum value in the input array for numerical stability.
  for (i = 0; i < size; ++i) {
    if (max_value < input[i]) {
      max_value = input[i];
    }
  }
  // Calculate the sum of the exponentials of the input elements, normalized by
  // the max value.
  for (i = 0; i < size; ++i) {
    sum += exp(input[i] - max_value);
  }
  // Normalize the input array with the softmax calculation.
  for (i = 0; i < size; ++i) {
    input[i] = exp(input[i] - max_value) / sum;
  }
}

std::string getLabel(const std::string &path, int idx) {
  std::ifstream in;
  in.exceptions(std::ios::failbit | std::ios::badbit);
  in.open(path);
  std::string label;
  for (int i = 0; i < idx; ++i)
    std::getline(in, label);
  std::getline(in, label);
  in.close();
  return label;
}

class Runner final : public buddy::runtime::InferenceRunner {
public:
  void run(const buddy::runtime::RunConfig &config) override {
    const auto manifest =
        buddy::runtime::ModelManifest::loadFromRax(config.raxPath);
    if (!config.referencePath.empty()) {
      auto pixels = loadBinary<float>(config.inputPath);
      auto reference = loadBinary<float>(config.referencePath);
      if (pixels.getSize() != 3 * 224 * 224 || reference.getSize() != 1000)
        throw std::runtime_error("Invalid AlexNet input or reference size");
      MemRef<float, 4> input(pixels.getData(),
                             std::vector<size_t>{1, 3, 224, 224});
      MemRef<float, 2> output(std::vector<size_t>{1, 1000}, false, 0);
      printf("Inference cycles: %lu\n",
             static_cast<unsigned long>(infer(manifest, output, input)));
      const float *values = output.getData(), *gold = reference.getData();
      const auto best = std::max_element(values, values + 1000) - values;
      const auto expected = std::max_element(gold, gold + 1000) - gold;
      if (check_output(values, gold, 1000, 1e-5f) || best != expected)
        throw std::runtime_error("AlexNet logits differ from the reference");
      return;
    }
    // Print the title of this example.

    // Define the sizes of the input and output tensors.

    // Create input and output containers for the image and model output.
    std::string imgPath = config.imagePath;
    dip::Image<float, 4> input(imgPath, dip::DIP_RGB, true /* norm */);
    MemRef<float, 4> inputResize = dip::Resize4D_NCHW(
        &input, dip::INTERPOLATION_TYPE::BILINEAR_INTERPOLATION,
        {1, 3, 224, 224} /*{image_cols, image_rows}*/);
    constexpr float Mean[] = {0.485f, 0.456f, 0.406f};
    constexpr float Std[] = {0.229f, 0.224f, 0.225f};
    float *inputData = inputResize.getData();
    for (size_t channel = 0; channel < 3; ++channel) {
      for (size_t pixel = 0; pixel < 224 * 224; ++pixel) {
        size_t index = channel * 224 * 224 + pixel;
        inputData[index] = (inputData[index] - Mean[channel]) / Std[channel];
      }
    }

    MemRef<float, 2> output(std::vector<size_t>{1, 1000}, false, 0);

    std::cout << "\033[34;1m[Log] \033[0mStarting inference..." << std::endl;
    const auto elapsed = infer(manifest, output, inputResize);
    std::cout << "Counter: " << elapsed << std::endl;

    auto out = output.getData();
    softmax(out, 1000);
    // Find the classification and print the result.
    float maxVal = out[0];
    int maxIdx = 0;
    for (int i = 1; i < 1000; ++i) {
      if (out[i] > maxVal) {
        maxVal = out[i];
        maxIdx = i;
      }
    }
    std::cout << "Classification Index: " << maxIdx << std::endl;
    std::cout << "Classification: " << getLabel(manifest.vocabPath, maxIdx)
              << std::endl;
    std::cout << "Probability: " << maxVal << std::endl;
  }
};

extern "C" buddy::runtime::InferenceRunner *buddy_create_inference_runner_v1() {
  return new Runner();
}
extern "C" void
buddy_destroy_inference_runner_v1(buddy::runtime::InferenceRunner *runner) {
  delete runner;
}
