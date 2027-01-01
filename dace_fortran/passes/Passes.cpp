// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// Passes.cpp  --  Registration dispatch for every bridge pass.
// ============================================================================

#include "passes/Passes.h"

#include "flang/Optimizer/Transforms/Passes.h"
#include "mlir/Conversion/ControlFlowToSCF/ControlFlowToSCF.h"
#include "mlir/Pass/PassInstrumentation.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"

namespace hlfir_bridge {

void registerAllBridgePasses() {
  static bool registered = false;
  if (registered) return;
  registered = true;

  // Upstream MLIR conversion / transform passes we run as part of the
  // default bridge pipeline.  The generated headers expose factories but
  // not registry calls, so we wrap them ourselves.
  mlir::registerPass([]() { return mlir::createLiftControlFlowToSCFPass(); });
  mlir::registerPass([]() { return mlir::createSCCPPass(); });
  mlir::registerPass([]() { return mlir::createCanonicalizerPass(); });
  mlir::registerPass([]() { return mlir::createCSEPass(); });
  mlir::registerPass([]() { return mlir::createSymbolDCEPass(); });
  // Upstream interprocedural inliner  --  relies on FIRInlinerInterface
  // registered by the Flang dialect to know how to inline fir.call.
  mlir::registerPass([]() { return mlir::createInlinerPass(); });

  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createPropagateShapesPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createVersionShapeScalarsPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createSnapshotDeclaredBoundsPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createRebaseInlinedDummiesPass(false); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createRebaseInlinedDummiesPass(true); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createInlineAllPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createLowerFirSelectCasePass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createLowerFirLogicalOpsPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createLowerArithMinMaxPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createEraseComponentNullInitPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createFlattenStructsPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createFlattenGlobalScalarReadsPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createSplitAoRDummiesPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createEliminateDoubleBufferTogglePass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createDefaultIntentPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createVerifyNoUnresolvedCallsPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createFoldElementAliasesPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createFoldCopyInOutPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createDropStubCallsPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createLowerAllocateSourcePass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createExpandVectorSubscriptGatherPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createExpandVectorSubscriptScatterPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createRejectPolymorphismPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createRewritePointerAssignsPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createRewriteSequenceAssociationPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createLiftReductionOperandsPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createLiftAllocArrayOfRecordsPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createLiftAosPointerRecordsPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createPruneUnreachablePass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createMarshalExternalStructsPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createUnwrapEvalInMemPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createStripErrorHelpersPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createRecordCallerDeallocationsPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createStripRuntimeIoPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createStripCharacterRuntimePass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createPreserveMutableGlobalsPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createMarkBoundsRemapViewsPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createFoldAssumedRankQueriesPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createPruneNeverAllocatedMemberDerefPass(); });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return createFoldConstantScalarsPass(); });
  // Flang's polymorphic-op conversion: statically devirtualises
  // ``fir.dispatch`` / ``fir.select_type`` ops whose target is
  // resolvable at compile time.  Run BEFORE
  // ``hlfir-reject-polymorphism`` so legitimately-monomorphic
  // dispatches succeed; surviving ops after the conversion are
  // truly runtime-polymorphic and get rejected.
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return fir::createPolymorphicOpConversion(); });
}

void installPassTracer(mlir::PassManager& pm) {
  struct PassTracer : public mlir::PassInstrumentation {
    void runBeforePass(mlir::Pass* pass, mlir::Operation* op) override {
      llvm::errs() << "HLFIR_PASS_TRACE before: " << pass->getName() << " on " << op->getName() << "\n";
    }
  };
  pm.addInstrumentation(std::make_unique<PassTracer>());
}

}  // namespace hlfir_bridge
