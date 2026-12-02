#include "Misc/AutomationTest.h"
#include "GaussianGlobalAccumulator.h"
#include "GaussianDataTypes.h"
#include "NanoGSGaussianSplatRenderer.h"
#include "RHICommandList.h"
#include "RHIGPUReadback.h"
#include "RenderCore.h"
#include "HAL/IConsoleManager.h"
#include "Algo/StableSort.h"

#if WITH_DEV_AUTOMATION_TESTS
namespace
{
struct FSortResult { TArray<uint32> Indices; double Milliseconds = 0; };

static FSortResult RunSort(const TArray<uint32>& Keys, bool bFast)
{
	FSortResult Result;
	IConsoleVariable* FastVar = IConsoleManager::Get().FindConsoleVariable(TEXT("gs.ParallelScatter"));
	const int32 Previous = FastVar->GetInt();
	FastVar->Set(bFast ? 1 : 0, ECVF_SetByCode);
	ENQUEUE_RENDER_COMMAND(TestGaussianSort)([&](FRHICommandListImmediate& Cmd)
	{
		FGaussianGlobalAccumulator Acc;
		Acc.ResizeIfNeeded(Cmd, Keys.Num());
		const uint32 Bytes = Keys.Num() * sizeof(uint32);
		void* Data = Cmd.LockBuffer(Acc.GlobalSortDistanceBuffer, 0, Bytes, RLM_WriteOnly);
		FMemory::Memcpy(Data, Keys.GetData(), Bytes);
		Cmd.UnlockBuffer(Acc.GlobalSortDistanceBuffer);
		uint32* Indices = static_cast<uint32*>(Cmd.LockBuffer(Acc.GlobalSortKeysBuffer, 0, Bytes, RLM_WriteOnly));
		for (int32 i = 0; i < Keys.Num(); ++i) Indices[i] = i;
		Cmd.UnlockBuffer(Acc.GlobalSortKeysBuffer);
		FRenderQueryPoolRHIRef Pool = RHICreateRenderQueryPool(RQT_AbsoluteTime, 2);
		FRHIPooledRenderQuery Start = Pool->AllocateQuery(), End = Pool->AllocateQuery();
		Cmd.EndRenderQuery(Start.GetQuery());
		FGaussianSplatRenderer::DispatchRadixSortGlobal(Cmd, &Acc, Keys.Num());
		Cmd.EndRenderQuery(End.GetQuery());
		FRHIGPUBufferReadback Readback(TEXT("GaussianSortTest"));
		Cmd.Transition(FRHITransitionInfo(Acc.GlobalSortKeysBuffer, ERHIAccess::Unknown, ERHIAccess::CopySrc));
		Readback.EnqueueCopy(Cmd, Acc.GlobalSortKeysBuffer, Bytes);
		Cmd.SubmitAndBlockUntilGPUIdle();
		Cmd.ImmediateFlush(EImmediateFlushType::FlushRHIThread);
		uint64 BeginTime = 0, EndTime = 0;
		if (RHIGetRenderQueryResult(Start.GetQuery(), BeginTime, true) && RHIGetRenderQueryResult(End.GetQuery(), EndTime, true))
			Result.Milliseconds = double(EndTime - BeginTime) / 1000.0;
		if (Readback.IsReady())
		{
			Result.Indices.SetNumUninitialized(Keys.Num());
			FMemory::Memcpy(Result.Indices.GetData(), Readback.Lock(Bytes), Bytes);
			Readback.Unlock();
		}
		Acc.Release();
	});
	FlushRenderingCommands();
	FastVar->Set(Previous, ECVF_SetByCode);
	return Result;
}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGaussianSortGPUPerformanceTest, "AdaShareGS.Rendering.StableRadixSortGPU",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FGaussianSortGPUPerformanceTest::RunTest(const FString&)
{
	if (GUsingNullRHI) { AddError(TEXT("This test requires a real GPU; omit -NullRHI.")); return false; }
	const int32 Counts[] = {1, 31, 32, 255, 256, 257, 1023, 1024, 1025, 137452, 150000};
	for (int32 Count : Counts)
	{
		TArray<uint32> Keys, Expected;
		for (int32 i = 0; i < Count; ++i)
		{
			Keys.Add((i % 7 == 0) ? 0xFFFFFFFFu : ((uint32(i) * 2654435761u) & 0xFFFF0FFFu));
			Expected.Add(i);
		}
		Algo::StableSort(Expected, [&](uint32 A, uint32 B) { return Keys[A] < Keys[B]; });
		const FSortResult Legacy = RunSort(Keys, false), Fast = RunSort(Keys, true);
		TestTrue(FString::Printf(TEXT("Legacy matches CPU stable sort (%d)"), Count), Legacy.Indices == Expected);
		TestTrue(FString::Printf(TEXT("Parallel matches CPU stable sort (%d)"), Count), Fast.Indices == Expected);
		if (Count >= 100000) AddInfo(FString::Printf(TEXT("GPU sort %d points: legacy=%.3f ms, parallel=%.3f ms"), Count, Legacy.Milliseconds, Fast.Milliseconds));
	}
	TArray<uint32> EqualKeys, EqualExpected;
	EqualKeys.Init(0x80808080u, 1025);
	for (int32 i = 0; i < EqualKeys.Num(); ++i) EqualExpected.Add(i);
	TestTrue(TEXT("Identical keys preserve point order across tile boundaries"), RunSort(EqualKeys, true).Indices == EqualExpected);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGaussianCompactGPUPerformanceTest, "AdaShareGS.Rendering.StableVisibleCompactionGPU",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FGaussianCompactGPUPerformanceTest::RunTest(const FString&)
{
	AddInfo(FString::Printf(TEXT("C++ view stride=%d"), int32(sizeof(FGaussianSplatViewData))));
	if (GUsingNullRHI) { AddError(TEXT("This test requires a real GPU; omit -NullRHI.")); return false; }
	for (int32 Count : {1, 257, 1025, 137452})
	for (int32 Mode = 0; Mode < 3; ++Mode)
	{
		TArray<FGaussianSplatViewData> Views;
		Views.SetNumZeroed(Count);
		TArray<uint32> Expected, Actual;
		for (int32 i = 0; i < Count; ++i)
		{
			const bool bVisible = Mode == 0 || (Mode == 1 && i % 3 == 0);
			// Equal depths must preserve input order after compaction and sorting.
			Views[i].ClipPosition = FVector4f(0, 0, 0.5f, bVisible ? 1.0f : -1.0f);
			if (bVisible) Expected.Add(i);
		}
		ENQUEUE_RENDER_COMMAND(TestGaussianCompact)([&](FRHICommandListImmediate& Cmd)
		{
			FGaussianGlobalAccumulator Acc;
			Acc.ResizeIfNeeded(Cmd, Count);
			const uint32 Bytes = Views.Num() * sizeof(FGaussianSplatViewData);
			void* Data = Cmd.LockBuffer(Acc.GlobalViewDataBuffer, 0, Bytes, RLM_WriteOnly);
			FMemory::Memcpy(Data, Views.GetData(), Bytes);
			Cmd.UnlockBuffer(Acc.GlobalViewDataBuffer);
			FGaussianSplatRenderer::DispatchCompactVisibleGlobal(Cmd, &Acc, Count);
			FGaussianSplatRenderer::DispatchRadixSortGlobalIndirect(Cmd, &Acc);
			FRHIGPUBufferReadback Args(TEXT("CompactArgs")), Indices(TEXT("CompactIndices"));
			Cmd.Transition(FRHITransitionInfo(Acc.GlobalDrawIndirectArgsBuffer, ERHIAccess::Unknown, ERHIAccess::CopySrc));
			Cmd.Transition(FRHITransitionInfo(Acc.GlobalSortKeysBuffer, ERHIAccess::Unknown, ERHIAccess::CopySrc));
			Args.EnqueueCopy(Cmd, Acc.GlobalDrawIndirectArgsBuffer, 5 * sizeof(uint32));
			Indices.EnqueueCopy(Cmd, Acc.GlobalSortKeysBuffer, Count * sizeof(uint32));
			Cmd.SubmitAndBlockUntilGPUIdle();
			Cmd.ImmediateFlush(EImmediateFlushType::FlushRHIThread);
			if (Args.IsReady() && Indices.IsReady())
			{
				const uint32* Values = static_cast<const uint32*>(Args.Lock(5 * sizeof(uint32)));
				const uint32 VisibleCount = Values[1];
				Args.Unlock();
				if (VisibleCount <= uint32(Count))
				{
					Actual.SetNumUninitialized(VisibleCount);
					FMemory::Memcpy(Actual.GetData(), Indices.Lock(Count * sizeof(uint32)), VisibleCount * sizeof(uint32));
					Indices.Unlock();
				}
			}
			Acc.Release();
		});
		FlushRenderingCommands();
		if (Actual != Expected)
		{
			AddInfo(FString::Printf(TEXT("Compaction mismatch: input=%d mode=%d expected=%d actual=%d first=%u"),
				Count, Mode, Expected.Num(), Actual.Num(), Actual.IsEmpty() ? 0u : Actual[0]));
		}
		TestTrue(FString::Printf(TEXT("Stable compaction count=%d mode=%d"), Count, Mode), Actual == Expected);
	}
	return true;
}
#endif
