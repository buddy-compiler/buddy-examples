//===- BankInterfaces.td - How Ball operations join the bank layer -*- tablegen -*-===//
//
// A Ball is a backend of ISA-level operations. Each of its computations is a
// pair of operations of the Ball's own dialect:
//   - a virtual operation on bank SSA values, implementing BankSSALowering.
//     The bank passes see which banks it reads and writes, and
//     assign-physical-banks turns it into the physical operation;
//   - a physical operation on bank numbers, implementing
//     PhysicalBankAssignment. lower-acc turns it into the Ball's
//     instructions.
// A Ball reads at most two source banks; bank 0 is the zero bank.
//
//===----------------------------------------------------------------------===//

#ifndef ACC_BANK_INTERFACES
#define ACC_BANK_INTERFACES

include "mlir/IR/OpBase.td"

def BankSSALowering : OpInterface<"BankSSALowering"> {
  let cppNamespace = "::buddy::acc";
  let description = [{
    A Ball computation on virtual banks. If it writes a bank, its one result
    is the destination bank after the computation.
  }];
  let methods = [
    InterfaceMethod<"The source banks it reads, at most two.",
                    "::llvm::SmallVector<::mlir::Value, 2>", "getSourceBanks">,
    InterfaceMethod<"The bank it writes, or a null value.", "::mlir::Value",
                    "getDestinationBank">,
    InterfaceMethod<"Whether it also reads the old destination.", "bool",
                    "readsDestination">,
    InterfaceMethod<[{
        Creates the physical operation on the physical banks `sources` and
        `destination` at the insertion point of `builder`. A computation
        without a destination receives bank 0.
      }], "::mlir::Operation *", "buildPhysical",
      (ins "::mlir::OpBuilder &":$builder,
           "::llvm::ArrayRef<int64_t>":$sources, "int64_t":$destination)>,
  ];
  let verify = [{
    auto ball = ::mlir::cast<ConcreteOp>($_op);
    bool writes = bool(ball.getDestinationBank());
    if ($_op->getNumResults() != unsigned(writes) ||
        (writes && !$_op->getResult(0).getType().isInteger(64)))
      return $_op->emitOpError("gives one i64 result per destination bank");
    if (ball.getSourceBanks().size() > 2)
      return $_op->emitOpError("reads at most two source banks");
    return ::mlir::success();
  }];
}

def PhysicalBankAssignment : OpInterface<"PhysicalBankAssignment"> {
  let cppNamespace = "::buddy::acc";
  let description = [{
    A Ball computation on physical banks. An operation that touches no bank
    has no sources and destination 0, the zero bank.
  }];
  let methods = [
    InterfaceMethod<"The physical source banks it reads, at most two.",
                    "::llvm::SmallVector<int64_t, 2>", "getSourceBanks">,
    InterfaceMethod<"The physical bank it writes.", "int64_t",
                    "getDestinationBank">,
    InterfaceMethod<[{
        Emits the Ball instructions of the operation at the insertion point
        of `builder`, or reports why the Ball cannot run it.
      }], "::mlir::LogicalResult", "lowerToInstructions",
      (ins "::mlir::OpBuilder &":$builder)>,
  ];
  let verify = [{
    if (::mlir::cast<ConcreteOp>($_op).getSourceBanks().size() > 2)
      return $_op->emitOpError("reads at most two source banks");
    return ::mlir::success();
  }];
}

#endif // ACC_BANK_INTERFACES
