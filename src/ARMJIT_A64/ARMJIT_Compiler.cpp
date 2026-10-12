/*
    Copyright 2016-2025 melonDS team, RSDuck

    This file is part of melonDS.

    melonDS is free software: you can redistribute it and/or modify it under
    the terms of the GNU General Public License as published by the Free
    Software Foundation, either version 3 of the License, or (at your option)
    any later version.

    melonDS is distributed in the hope that it will be useful, but WITHOUT ANY
    WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
    FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

    You should have received a copy of the GNU General Public License along
    with melonDS. If not, see http://www.gnu.org/licenses/.
*/

#include "ARMJIT_Compiler.h"

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "../ARMJIT_Internal.h"
#include "../ARMInterpreter.h"
#include "../ARMJIT.h"
#include "../NDS.h"
#include "../ARMJIT_Global.h"

#include <stdlib.h>

using namespace Arm64Gen;

extern "C" void ARM_Ret();
// block linking: the exit slot that took its link path and its CPU (ARM_Dispatch calls melonds_jit_link_pending
// when the slot is set)
extern "C" uint64_t melonds_jit_link[2];
uint64_t melonds_jit_link[2] = {0, 0};

namespace melonDS
{

/*

    Recompiling classic ARM to ARMv8 code is at the same time
    easier and trickier than compiling to a less related architecture
    like x64. At one hand you can translate a lot of instructions directly.
    But at the same time, there are a ton of exceptions, like for
    example ADD and SUB can't have a RORed second operand on ARMv8.
 
    While writing a JIT when an instruction is recompiled into multiple ones
    not to write back until you've read all the other operands!
*/

template <>
const ARM64Reg RegisterCache<Compiler, ARM64Reg>::NativeRegAllocOrder[] =
{
    W19, W20, W21, W22, W23, W24, W25,
    W8, W9, W10, W11, W12, W13, W14, W15
};
template <>
const int RegisterCache<Compiler, ARM64Reg>::NativeRegsAvailable = 15;

const BitSet32 CallerSavedPushRegs({W8, W9, W10, W11, W12, W13, W14, W15});

void Compiler::MovePC()
{
    ADD(MapReg(15), MapReg(15), Thumb ? 2 : 4);
}

void Compiler::A_Comp_MRS()
{
    Comp_AddCycles_C();

    ARM64Reg rd = MapReg(CurInstr.A_Reg(12));

    if (CurInstr.Instr & (1 << 22))
    {
        ANDI2R(W5, RCPSR, 0x1F);
        MOVI2R(W3, 0);
        MOVI2R(W1, 15 - 8);
        BL(ReadBanked);
        MOV(rd, W3);
    }
    else
        MOV(rd, RCPSR);
}

void UpdateModeTrampoline(ARM* arm, u32 oldmode, u32 newmode)
{
    arm->UpdateMode(oldmode, newmode);
}

void Compiler::A_Comp_MSR()
{
    InvalidateHostFlags();

    Comp_AddCycles_C();

    ARM64Reg val;
    if (CurInstr.Instr & (1 << 25))
    {
        val = W0;
        MOVI2R(val, melonDS::ROR((CurInstr.Instr & 0xFF), ((CurInstr.Instr >> 7) & 0x1E)));
    }
    else
    {
        val = MapReg(CurInstr.A_Reg(0));
    }

    u32 mask = 0;
    if (CurInstr.Instr & (1<<16)) mask |= 0x000000FF;
    if (CurInstr.Instr & (1<<17)) mask |= 0x0000FF00;
    if (CurInstr.Instr & (1<<18)) mask |= 0x00FF0000;
    if (CurInstr.Instr & (1<<19)) mask |= 0xFF000000;

    if (CurInstr.Instr & (1 << 22))
    {
        ANDI2R(W5, RCPSR, 0x1F);
        MOVI2R(W3, 0);
        MOVI2R(W1, 15 - 8);
        BL(ReadBanked);

        MOVI2R(W1, mask);
        MOVI2R(W2, mask & 0xFFFFFF00);
        ANDI2R(W5, RCPSR, 0x1F);
        CMP(W5, 0x10);
        CSEL(W1, W2, W1, CC_EQ);

        BIC(W3, W3, W1);
        AND(W0, val, W1);
        ORR(W3, W3, W0);

        MOVI2R(W1, 15 - 8);

        BL(WriteBanked);
    }
    else
    {
        mask &= 0xFFFFFFDF;
        CPSRDirty = true;

        if ((mask & 0xFF) == 0)
        {
            ANDI2R(RCPSR, RCPSR, ~mask);
            ANDI2R(W0, val, mask);
            ORR(RCPSR, RCPSR, W0);
        }
        else
        {
            MOVI2R(W2, mask);
            MOVI2R(W3, mask & 0xFFFFFF00);
            ANDI2R(W1, RCPSR, 0x1F);
            // W1 = first argument
            CMP(W1, 0x10);
            CSEL(W2, W3, W2, CC_EQ);

            BIC(RCPSR, RCPSR, W2);
            AND(W0, val, W2);
            ORR(RCPSR, RCPSR, W0);

            MOV(W2, RCPSR);
            MOV(X0, RCPU);

            PushRegs(true, true);
            QuickCallFunction(X3, UpdateModeTrampoline);
            PopRegs(true, true);
        }
    }
}


void Compiler::PushRegs(bool saveHiRegs, bool saveRegsToBeChanged, bool allowUnload)
{
    BitSet32 loadedRegs(RegCache.LoadedRegs);

    if (saveHiRegs)
    {
        BitSet32 hiRegsLoaded(RegCache.LoadedRegs & 0x7F00);
        for (int reg : hiRegsLoaded)
        {
            if (Thumb || CurInstr.Cond() == 0xE)
                RegCache.UnloadRegister(reg);
            else
                SaveReg(reg, RegCache.Mapping[reg]);
            // prevent saving the register twice
            loadedRegs[reg] = false;
        }
    }

    for (int reg : loadedRegs)
    {
        if (CallerSavedPushRegs[RegCache.Mapping[reg]]
            && (saveRegsToBeChanged || !((1<<reg) & CurInstr.Info.DstRegs && !((1<<reg) & CurInstr.Info.SrcRegs))))
        {
            if ((Thumb || CurInstr.Cond() == 0xE) && !((1 << reg) & (CurInstr.Info.DstRegs|CurInstr.Info.SrcRegs)) && allowUnload)
                RegCache.UnloadRegister(reg);
            else
                SaveReg(reg, RegCache.Mapping[reg]);
        }
    }
}

void Compiler::PopRegs(bool saveHiRegs, bool saveRegsToBeChanged)
{
    BitSet32 loadedRegs(RegCache.LoadedRegs);
    for (int reg : loadedRegs)
    {
        if ((saveHiRegs && reg >= 8 && reg < 15)
            || (CallerSavedPushRegs[RegCache.Mapping[reg]]
                && (saveRegsToBeChanged || !((1<<reg) & CurInstr.Info.DstRegs && !((1<<reg) & CurInstr.Info.SrcRegs)))))
        {
            LoadReg(reg, RegCache.Mapping[reg]);
        }
    }
}

Compiler::Compiler(melonDS::NDS& nds) : Arm64Gen::ARM64XEmitter(), NDS(nds)
{
#ifdef __SWITCH__
    JitRWBase = aligned_alloc(0x1000, JitMemSize);

    JitRXStart = (u8*)&__start__ - JitMemSize - 0x1000;
    virtmemLock();
    JitRWStart = virtmemFindAslr(JitMemSize, 0x1000);
    MemoryInfo info = {0};
    u32 pageInfo = {0};
    int i = 0;
    while (JitRXStart != NULL)
    {
        svcQueryMemory(&info, &pageInfo, (u64)JitRXStart);
        if (info.type != MemType_Unmapped)
            JitRXStart = (void*)((u8*)info.addr - JitMemSize - 0x1000);
        else
            break;
        if (i++ > 8)
        {
            Log(LogLevel::Error, "couldn't find unmapped place for jit memory\n");
            JitRXStart = NULL;
        }
    }

    assert(JitRXStart != NULL);

    bool succeded = R_SUCCEEDED(svcMapProcessCodeMemory(envGetOwnProcessHandle(), (u64)JitRXStart, (u64)JitRWBase, JitMemSize));
    assert(succeded);
    succeded = R_SUCCEEDED(svcSetProcessMemoryPermission(envGetOwnProcessHandle(), (u64)JitRXStart, JitMemSize, Perm_Rx));
    assert(succeded);
    succeded = R_SUCCEEDED(svcMapProcessMemory(JitRWStart, envGetOwnProcessHandle(), (u64)JitRXStart, JitMemSize));
    assert(succeded);

    virtmemUnlock();

    SetCodeBase((u8*)JitRWStart, (u8*)JitRXStart);
    JitMemMainSize = JitMemSize;
#else
    ARMJIT_Global::Init();

    CodeMemBase = ARMJIT_Global::AllocateCodeMem();
    nds.JIT.JitEnableWrite();

    SetCodeBase(reinterpret_cast<u8*>(CodeMemBase), reinterpret_cast<u8*>(CodeMemBase));
    JitMemMainSize = ARMJIT_Global::CodeMemorySliceSize;
#endif
    SetCodePtr(0);

    {
        // patch 0007's code generation improvements: MELONDS_JIT_OLDCODEGEN=1 turns all of them off, or one
        // MELONDS_JIT_NO<name>=1 each
        const bool old = getenv("MELONDS_JIT_OLDCODEGEN") && atoi(getenv("MELONDS_JIT_OLDCODEGEN"));
        OptFastEntry = !old && !getenv("MELONDS_JIT_NOFASTENTRY");
        OptCondExit = !old && !getenv("MELONDS_JIT_NOCONDEXIT");
        OptMemAddr = !old && !getenv("MELONDS_JIT_NOMEMADDR");
        OptCodeStores = !old && !getenv("MELONDS_JIT_NOCODESTORES");
        OptDead = !old && !getenv("MELONDS_JIT_NODEAD");
        OptExitStub = !old && !getenv("MELONDS_JIT_NOEXITSTUB");
        OptDynAddr = OptExitStub && !getenv("MELONDS_JIT_NODYNADDR");
        OptDynCache = OptDynAddr && !getenv("MELONDS_JIT_NODYNCACHE") && !getenv("MELONDS_JIT_NOLINK");
        OptExitPC = OptExitStub && !getenv("MELONDS_JIT_NOEXITPC") && !getenv("MELONDS_JIT_NOLINK");   // (ExitCheckPC)
        OptSelfLoop = OptExitPC && !getenv("MELONDS_JIT_NOSELFLOOP");
        OptKeepFlags = !old && !getenv("MELONDS_JIT_NOKEEPFLAGS");
        // LOOPREGS only with MELONDS_JIT_LOOPREGS=1: on an RG DS Plus, HeartGold (USA) goes to a black screen at its
        // first overworld frame with it (frame 1200 of tools/device/hgquick.sh's walk), and fine with it off alone.
        // Every test ROM's pictures and RAM were identical with it, so the cause (a loop the tests don't have) is
        // still to be found: until then it is off.
        {
            const char* lr = getenv("MELONDS_JIT_LOOPREGS");
            OptLoopRegs = OptSelfLoop && OptCondExit && lr && atoi(lr) && !getenv("MELONDS_JIT_NOLOOPREGS");
        }
        // (LOOPREGS's parts, to tell them apart: the Timestamp's address in a free register, the check by the
        // difference's sign, the way round without flags and CPSR, single-register block transfers)
        LoopNoTs = getenv("MELONDS_JIT_NOLOOPTS");
        LoopNoSigned = getenv("MELONDS_JIT_NOLOOPSIGNED");
        LoopNoLazy = LoopNoSigned || getenv("MELONDS_JIT_NOLOOPLAZY");
        LoopNoXfer = getenv("MELONDS_JIT_NOLOOPXFER");
        OptLazyFlags = OptKeepFlags && !getenv("MELONDS_JIT_NOLAZYFLAGS");
        FlagsWatch = OptLazyFlags;
        OptFoldExit = OptCondExit && !getenv("MELONDS_JIT_NOFOLDEXIT") && !getenv("MELONDS_JIT_NOLINK");
        // the entry prologue: MOVZ, and a MOVK for each other non-zero halfword of the CPU's fast memory base
        for (int num = 0; num < 2; num++)
        {
            const u64 base = (u64)(uintptr_t)(num == 0 ? NDS.JIT.Memory.FastMem9Start : NDS.JIT.Memory.FastMem7Start);
            u32 n = 1;
            for (int hw = 1; hw < 4; hw++)
                n += ((base >> (16 * hw)) & 0xFFFF) != 0;
            EntrySkip[num] = OptFastEntry ? 4 * n : 0;
        }
    }

    for (int i = 0; i < 3; i++)
    {
        JumpToFuncs9[i] = Gen_JumpTo9(i);
        JumpToFuncs7[i] = Gen_JumpTo7(i);
    }
    Gen_ExitStubs(0);
    Gen_ExitStubs(1);

    /*
        W4 - whether the register was written to
        W5 - mode
        W1 - reg num
        W3 - in/out value of reg
    */
    {
        ReadBanked = GetRXPtr();

        ADD(X2, RCPU, X1, ArithOption(X2, ST_LSL, 2));
        CMP(W5, 0x11);
        FixupBranch fiq = B(CC_EQ);
        SUBS(W1, W1, 13 - 8);
        ADD(X2, RCPU, X1, ArithOption(X2, ST_LSL, 2));
        FixupBranch notEverything = B(CC_LT);
        CMP(W5, 0x12);
        FixupBranch irq = B(CC_EQ);
        CMP(W5, 0x13);
        FixupBranch svc = B(CC_EQ);
        CMP(W5, 0x17);
        FixupBranch abt = B(CC_EQ);
        CMP(W5, 0x1B);
        FixupBranch und = B(CC_EQ);
        SetJumpTarget(notEverything);
        RET();

        SetJumpTarget(fiq);
        LDR(INDEX_UNSIGNED, W3, X2, offsetof(ARM, R_FIQ));
        RET();
        SetJumpTarget(irq);
        LDR(INDEX_UNSIGNED, W3, X2, offsetof(ARM, R_IRQ));
        RET();
        SetJumpTarget(svc);
        LDR(INDEX_UNSIGNED, W3, X2, offsetof(ARM, R_SVC));
        RET();
        SetJumpTarget(abt);
        LDR(INDEX_UNSIGNED, W3, X2, offsetof(ARM, R_ABT));
        RET();
        SetJumpTarget(und);
        LDR(INDEX_UNSIGNED, W3, X2, offsetof(ARM, R_UND));
        RET();
    }
    {
        WriteBanked = GetRXPtr();

        ADD(X2, RCPU, X1, ArithOption(X2, ST_LSL, 2));
        CMP(W5, 0x11);
        FixupBranch fiq = B(CC_EQ);
        SUBS(W1, W1, 13 - 8);
        ADD(X2, RCPU, X1, ArithOption(X2, ST_LSL, 2));
        FixupBranch notEverything = B(CC_LT);
        CMP(W5, 0x12);
        FixupBranch irq = B(CC_EQ);
        CMP(W5, 0x13);
        FixupBranch svc = B(CC_EQ);
        CMP(W5, 0x17);
        FixupBranch abt = B(CC_EQ);
        CMP(W5, 0x1B);
        FixupBranch und = B(CC_EQ);
        SetJumpTarget(notEverything);
        MOVI2R(W4, 0);
        RET();

        SetJumpTarget(fiq);
        STR(INDEX_UNSIGNED, W3, X2, offsetof(ARM, R_FIQ));
        MOVI2R(W4, 1);
        RET();
        SetJumpTarget(irq);
        STR(INDEX_UNSIGNED, W3, X2, offsetof(ARM, R_IRQ));
        MOVI2R(W4, 1);
        RET();
        SetJumpTarget(svc);
        STR(INDEX_UNSIGNED, W3, X2, offsetof(ARM, R_SVC));
        MOVI2R(W4, 1);
        RET();
        SetJumpTarget(abt);
        STR(INDEX_UNSIGNED, W3, X2, offsetof(ARM, R_ABT));
        MOVI2R(W4, 1);
        RET();
        SetJumpTarget(und);
        STR(INDEX_UNSIGNED, W3, X2, offsetof(ARM, R_UND));
        MOVI2R(W4, 1);
        RET();
    }

    // the patched (faulted) fast memory accesses' functions; with OptKeepFlags they keep the host's NZCV
    const BitSet32 patchSaved = OptKeepFlags ? BitSet32({16, 30}) | CallerSavedPushRegs : BitSet32({30}) | CallerSavedPushRegs;
    for (int consoleType = 0; consoleType < 2; consoleType++)
    {
        for (int num = 0; num < 2; num++)
        {
            for (int size = 0; size < 3; size++)
            {
                for (int reg = 0; reg < 32; reg++)
                {
                    if (!(reg == W4 || (reg >= W8 && reg <= W15) || (reg >= W19 && reg <= W25)))
                        continue;
                    ARM64Reg rdMapped = (ARM64Reg)reg;
                    PatchedStoreFuncs[consoleType][num][size][reg] = GetRXPtr();
                    if (num == 0)
                    {
                        MOV(X1, RCPU);
                        MOV(W2, rdMapped);
                    }
                    else
                    {
                        MOV(W1, rdMapped);
                    }
                    if (OptKeepFlags)
                        MRS(X16, FIELD_NZCV);   // (the host's flags survive the call: they may hold the guest's)
                    ABI_PushRegisters(patchSaved);
                    if (consoleType == 0)
                    {
                        switch ((8 << size) |  num)
                        {
                        case 32: QuickCallFunction(X3, SlowWrite9<u32, 0>); break;
                        case 33: QuickCallFunction(X3, SlowWrite7<u32, 0>); break;
                        case 16: QuickCallFunction(X3, SlowWrite9<u16, 0>); break;
                        case 17: QuickCallFunction(X3, SlowWrite7<u16, 0>); break;
                        case 8: QuickCallFunction(X3, SlowWrite9<u8, 0>); break;
                        case 9: QuickCallFunction(X3, SlowWrite7<u8, 0>); break;
                        }
                    }
                    else
                    {
                        switch ((8 << size) |  num)
                        {
                        case 32: QuickCallFunction(X3, SlowWrite9<u32, 1>); break;
                        case 33: QuickCallFunction(X3, SlowWrite7<u32, 1>); break;
                        case 16: QuickCallFunction(X3, SlowWrite9<u16, 1>); break;
                        case 17: QuickCallFunction(X3, SlowWrite7<u16, 1>); break;
                        case 8: QuickCallFunction(X3, SlowWrite9<u8, 1>); break;
                        case 9: QuickCallFunction(X3, SlowWrite7<u8, 1>); break;
                        }
                    }
                    
                    ABI_PopRegisters(patchSaved);
                    if (OptKeepFlags)
                        _MSR(FIELD_NZCV, X16);
                    RET();

                    for (int signextend = 0; signextend < 2; signextend++)
                    {
                        PatchedLoadFuncs[consoleType][num][size][signextend][reg] = GetRXPtr();
                        if (num == 0)
                            MOV(X1, RCPU);
                        if (OptKeepFlags)
                            MRS(X16, FIELD_NZCV);
                        ABI_PushRegisters(patchSaved);
                        if (consoleType == 0)
                        {
                            switch ((8 << size) |  num)
                            {
                            case 32: QuickCallFunction(X3, SlowRead9<u32, 0>); break;
                            case 33: QuickCallFunction(X3, SlowRead7<u32, 0>); break;
                            case 16: QuickCallFunction(X3, SlowRead9<u16, 0>); break;
                            case 17: QuickCallFunction(X3, SlowRead7<u16, 0>); break;
                            case 8: QuickCallFunction(X3, SlowRead9<u8, 0>); break;
                            case 9: QuickCallFunction(X3, SlowRead7<u8, 0>); break;
                            }
                        }
                        else
                        {
                            switch ((8 << size) |  num)
                            {
                            case 32: QuickCallFunction(X3, SlowRead9<u32, 1>); break;
                            case 33: QuickCallFunction(X3, SlowRead7<u32, 1>); break;
                            case 16: QuickCallFunction(X3, SlowRead9<u16, 1>); break;
                            case 17: QuickCallFunction(X3, SlowRead7<u16, 1>); break;
                            case 8: QuickCallFunction(X3, SlowRead9<u8, 1>); break;
                            case 9: QuickCallFunction(X3, SlowRead7<u8, 1>); break;
                            }
                        }
                        ABI_PopRegisters(patchSaved);
                        if (OptKeepFlags)
                            _MSR(FIELD_NZCV, X16);
                        if (size == 32)
                            MOV(rdMapped, W0);
                        else if (signextend)
                            SBFX(rdMapped, W0, 0, 8 << size);
                        else
                            UBFX(rdMapped, W0, 0, 8 << size);
                        RET();
                    }
                }
            }
        }
    }

    FlushIcache();

    JitMemSecondarySize = 1024*1024*4;

    JitMemMainSize -= GetCodeOffset();
    JitMemMainSize -= JitMemSecondarySize;

    SetCodeBase((u8*)GetRWPtr(), (u8*)GetRXPtr());

    // DynExit's code base, now that it is known
    for (int num = 0; num < 2; num++)
    for (int c = 0; c < 2; c++)
    {
        // (+ the entry prologue's size: a linked entry skips it)
        const u64 base = (u64)(uintptr_t)GetRXBase() + EntrySkip[num];
        u32* p = DynExitBase[num][c];
        if (DynExitLiteral)
        {
            memcpy(p, &base, 8);   // (data: the stub loads it)
            if (DynExitBaseA[num][c])
                memcpy(DynExitBaseA[num][c], &base, 8);
            continue;
        }
        p[0] = 0xD2800000 | ((u32)(base & 0xFFFF) << 5) | 17;                       // movz x17, #.., lsl #0
        for (int hw = 1; hw < 4; hw++)
            p[hw] = 0xF2800000 | (hw << 21) | ((u32)((base >> (16 * hw)) & 0xFFFF) << 5) | 17;  // movk x17, #.., lsl #16*hw
        FlushIcacheSection((u8*)p, (u8*)(p + 4));
    }

    LinkBlocks = !getenv("MELONDS_JIT_NOLINK");
    if (getenv("MELONDS_JIT_PERFMAP"))
    {
        // (MELONDS_JIT_PERFDIR: somewhere else than /tmp, for runs side by side)
        const char* dir = getenv("MELONDS_JIT_PERFDIR") ? getenv("MELONDS_JIT_PERFDIR") : "/tmp";
        char path[512];
        snprintf(path, sizeof(path), "%s/perf-%d.map", dir, (int)getpid());
        PerfMap = fopen(path, "w");
        snprintf(path, sizeof(path), "%s/melonjit-%d.code", dir, (int)getpid());
        CodeDump = fopen(path, "wb");
        // the shared stubs too, named stub_<id>: e9xx/e7xx JumpTo (kind), ec0n ExitCheck, ed0n DynExit, eb00 the
        // banked register and patched memory functions
        const u8* order[] = {(u8*)JumpToFuncs9[0], (u8*)JumpToFuncs7[0], (u8*)JumpToFuncs9[1],
            (u8*)JumpToFuncs7[1], (u8*)JumpToFuncs9[2], (u8*)JumpToFuncs7[2], (u8*)StubsStart[0], (u8*)StubsStart[1],
            (u8*)StubsStart[2], (u8*)StubsStart[3], (u8*)ReadBanked, GetRXBase()};
        const u32 ids[] = {0xe900, 0xe700, 0xe901, 0xe701, 0xe902, 0xe702, 0xec00, 0xed00, 0xec01, 0xed01, 0xeb00};
        for (int i = 0; i < 11; i++)
            DumpBlock("stub", ids[i], order[i], order[i + 1]);
    }
}

void Compiler::DumpBlock(const char* name, u32 addr, const u8* start, const u8* end)
{
    // perf's JIT map ("start size name") and the code itself (u64 start, u32 size, the bytes), for profiling
    if (!PerfMap || end <= start)
        return;
    fprintf(PerfMap, "%lx %lx %s_%08x\n", (unsigned long)(uintptr_t)start, (unsigned long)(end - start), name, addr);
    fflush(PerfMap);
    u64 at = (u64)(uintptr_t)start;
    u32 n = (u32)(end - start);
    fwrite(&at, 8, 1, CodeDump);
    fwrite(&n, 4, 1, CodeDump);
    fwrite(start, 1, n, CodeDump);
    fflush(CodeDump);
}

Compiler::~Compiler()
{
#ifdef __SWITCH__
    if (JitRWStart != NULL)
    {
        bool succeded = R_SUCCEEDED(svcUnmapProcessMemory(JitRWStart, envGetOwnProcessHandle(), (u64)JitRXStart, JitMemSize));
        assert(succeded);
        succeded = R_SUCCEEDED(svcUnmapProcessCodeMemory(envGetOwnProcessHandle(), (u64)JitRXStart, (u64)JitRWBase, JitMemSize));
        assert(succeded);
        free(JitRWBase);
    }
#endif

    ARMJIT_Global::FreeCodeMem(CodeMemBase);
    ARMJIT_Global::DeInit();
}

void Compiler::LoadCycles()
{
    LDR(INDEX_UNSIGNED, RCycles, RCPU, offsetof(ARM, Cycles));
}

void Compiler::SaveCycles()
{
    STR(INDEX_UNSIGNED, RCycles, RCPU, offsetof(ARM, Cycles));
}

void Compiler::LoadReg(int reg, ARM64Reg nativeReg)
{
    if (reg == 15)
        MOVI2R(nativeReg, R15);
    else
        LDR(INDEX_UNSIGNED, nativeReg, RCPU, offsetof(ARM, R) + reg*4);
}

void Compiler::SaveReg(int reg, ARM64Reg nativeReg)
{
    STR(INDEX_UNSIGNED, nativeReg, RCPU, offsetof(ARM, R) + reg*4);
}

void Compiler::LoadCPSR()
{
    assert(!CPSRDirty);
    LDR(INDEX_UNSIGNED, RCPSR, RCPU, offsetof(ARM, CPSR));
}

void Compiler::SaveCPSR(bool markClean)
{
    if (CPSRDirty)
    {
        STR(INDEX_UNSIGNED, RCPSR, RCPU, offsetof(ARM, CPSR));
        CPSRDirty = CPSRDirty && !markClean;
    }
}

FixupBranch Compiler::CheckCondition(u32 cond)
{
    // the guest flags a condition reads: EQ NE Z, CS CC C, MI PL N, VS VC V, HI LS C Z, GE LT N V, GT LE N Z V
    static const u8 condFlags[16] = {4, 4, 2, 2, 8, 8, 1, 1, 6, 6, 9, 9, 0xD, 0xD, 0, 0};
    if (cond < 0xE && (condFlags[cond] & ~HostFlagsValid()) == 0)
        return B((CCFlags)(cond ^ 1));

    if (cond >= 0x8)
    {
        LSR(W1, RCPSR, 28);
        MOVI2R(W2, 1);
        LSLV(W2, W2, W1);
        ANDI2R(W2, W2, ARM::ConditionTable[cond], W3);

        return CBZ(W2);
    }
    else
    {
        u8 bit = (28 + ((~(cond >> 1) & 1) << 1 | (cond >> 2 & 1) ^ (cond >> 1 & 1)));

        if (cond & 1)
            return TBNZ(RCPSR, bit);
        else
            return TBZ(RCPSR, bit);
    }
}

#define F(x) &Compiler::A_Comp_##x
const Compiler::CompileFunc A_Comp[ARMInstrInfo::ak_Count] =
{
    // AND
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    // EOR
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    // SUB
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    // RSB
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    // ADD
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    // ADC
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    // SBC
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    // RSC
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    // ORR
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    // MOV
    F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp),
    F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp),
    // BIC
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp), F(ALUTriOp),
    // MVN
    F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp),
    F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp), F(ALUMovOp),
    // TST
    F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp),
    // TEQ
    F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp),
    // CMP
    F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp),
    // CMN
    F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp), F(ALUCmpOp),
    // Mul
    F(Mul), F(Mul), F(Mul_Long), F(Mul_Long), F(Mul_Long), F(Mul_Long), F(Mul_Short), F(Mul_Short), F(Mul_Short), F(Mul_Short), F(Mul_Short),
    // ARMv5 exclusives
    F(Clz), NULL, NULL, NULL, NULL, 
    
    // STR
    F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB),
    // STRB
    F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB),
    // LDR
    F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB),
    // LDRB
    F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB), F(MemWB),
    // STRH
    F(MemHD), F(MemHD), F(MemHD), F(MemHD),
    // LDRD
    NULL, NULL, NULL, NULL,
    // STRD
    NULL, NULL, NULL, NULL,
    // LDRH
    F(MemHD), F(MemHD), F(MemHD), F(MemHD),
    // LDRSB
    F(MemHD), F(MemHD), F(MemHD), F(MemHD),
    // LDRSH
    F(MemHD), F(MemHD), F(MemHD), F(MemHD),
    // Swap
    NULL, NULL,
    // LDM, STM
    F(LDM_STM), F(LDM_STM),
    // Branch
    F(BranchImm), F(BranchImm), F(BranchImm), F(BranchXchangeReg), F(BranchXchangeReg),
    // Special
    NULL, F(MSR), F(MSR), F(MRS), NULL, NULL, NULL,
    &Compiler::Nop
};
#undef F
#define F(x) &Compiler::T_Comp_##x
const Compiler::CompileFunc T_Comp[ARMInstrInfo::tk_Count] =
{
    // Shift imm
    F(ShiftImm), F(ShiftImm), F(ShiftImm),
    // Add/sub tri operand
    F(AddSub_), F(AddSub_), F(AddSub_), F(AddSub_),
    // 8 bit imm
    F(ALUImm8), F(ALUImm8), F(ALUImm8), F(ALUImm8),
    // ALU
    F(ALU), F(ALU), F(ALU), F(ALU), F(ALU), F(ALU), F(ALU), F(ALU),
    F(ALU), F(ALU), F(ALU), F(ALU), F(ALU), F(ALU), F(ALU), F(ALU),
    // ALU hi reg
    F(ALU_HiReg), F(ALU_HiReg), F(ALU_HiReg),
    // PC/SP relative ops
    F(RelAddr), F(RelAddr), F(AddSP),
    // LDR PC rel
    F(LoadPCRel),
    // LDR/STR reg offset
    F(MemReg), F(MemReg), F(MemReg), F(MemReg),
    // LDR/STR sign extended, half
    F(MemRegHalf), F(MemRegHalf), F(MemRegHalf), F(MemRegHalf),
    // LDR/STR imm offset
    F(MemImm), F(MemImm), F(MemImm), F(MemImm),
    // LDR/STR half imm offset
    F(MemImmHalf), F(MemImmHalf),
    // LDR/STR sp rel
    F(MemSPRel), F(MemSPRel),
    // PUSH/POP
    F(PUSH_POP), F(PUSH_POP),
    // LDMIA, STMIA
    F(LDMIA_STMIA), F(LDMIA_STMIA),
    // Branch
    F(BCOND), F(BranchXchangeReg), F(BranchXchangeReg), F(B), F(BL_LONG_1), F(BL_LONG_2),
    // Unk, SVC
    NULL, NULL,
    F(BL_Merged)
};

bool Compiler::CanCompile(bool thumb, u16 kind)
{
    return (thumb ? T_Comp[kind] : A_Comp[kind]) != NULL;
}

void Compiler::Comp_BranchSpecialBehaviour(bool taken)
{
    if (taken && CurInstr.BranchFlags & branch_IdleBranch)
    {
        MOVI2R(W0, 1);
        STRB(INDEX_UNSIGNED, W0, RCPU, offsetof(ARM, IdleLoop));
    }

    if ((CurInstr.BranchFlags & branch_FollowCondNotTaken && taken)
        || (CurInstr.BranchFlags & branch_FollowCondTaken && !taken))
    {
        RegCache.PrepareExit();

        if (ConstantCycles)
            ADD(RCycles, RCycles, ConstantCycles);
        if (taken)
            Comp_Exit(LastJumpKnown, LastJumpR15, LastJumpThumb, LastJumpKnown && JumpR15Deferred);
        else
            Comp_Exit(true, R15, Thumb);    // not taken: on to the next instruction (its R15 is stored)
    }
}

void Compiler::Comp_Exit(bool known, u32 knownR15, bool thumbAfter, bool storeR15)
{
    // (an exit doesn't come back: the code after it has the host flags the code before it had, and its pending
    // flags: they go in RCPSR on the exit's way only)
    const u32 epoch = FlagsEpoch;
    const bool pending = PendingFlags;
    const bool selfLoop = LinkBlocks && known && OptSelfLoop && storeR15 && !R15Stored && knownR15 == BlockEntryR15
        && thumbAfter == Thumb;
    // the way round a LoopMode loop that puts all four flags in RCPSR before reading any: they needn't go in
    // RCPSR (nor RCPSR in memory: only the interpreter and the loop read it, and CPSRDirty is set past the loop's
    // start), only on the ways out, from x1 (the check overwrites NZCV)
    ExitLazyLoop = selfLoop && LoopMode && OptLazyFlags && !LoopNoLazy && !LoopFlagsEarlyRead && LoopFlagsWritten == 0xF;
    ExitFlagsPending = pending && ExitLazyLoop;
    if (ExitFlagsPending)
        PendingFlags = false;   // (the loop's check leaves NZCV as it is)
    else
        FlushFlags();
    Comp_ExitTo(known, knownR15, thumbAfter, storeR15);
    PendingFlags = pending;
    ExitFlagsPending = ExitLazyLoop = false;
    FlagsEpoch = epoch;
}

void Compiler::FlushFlags()
{
    // the pending flags into RCPSR, as Comp_RetriveFlags does
    if (!PendingFlags)
        return;
    PendingFlags = false;
    MRS(X17, FIELD_NZCV);
    ANDI2R(RCPSR, RCPSR, 0x0FFFFFFF);
    ORR(RCPSR, RCPSR, W17);
}

void Compiler::FlagsTouched()
{
    // (the emitter, before an instruction that changes NZCV or touches RCPSR)
    if (PendingFlags)
        FlushFlags();
}

bool Compiler::DropsPendingFlags(const FetchedInstr& in)
{
    // an unconditional arithmetic instruction that reads no flags, sets two or more (so all four go in RCPSR from
    // NZCV, Comp_RetriveFlags) and doesn't jump
    if (__builtin_popcount(in.SetFlags & 0xF) < 2 || (in.Info.ReadFlags & 0xF) || (in.Info.DstRegs & (1 << 15)))
        return false;
    const u16 k = in.Info.Kind;
    if (Thumb)
        return k == ARMInstrInfo::tk_ADD_REG_ || k == ARMInstrInfo::tk_SUB_REG_ || k == ARMInstrInfo::tk_ADD_IMM_
            || k == ARMInstrInfo::tk_SUB_IMM_ || k == ARMInstrInfo::tk_CMP_IMM || k == ARMInstrInfo::tk_ADD_IMM
            || k == ARMInstrInfo::tk_SUB_IMM || k == ARMInstrInfo::tk_NEG_REG || k == ARMInstrInfo::tk_CMP_REG
            || k == ARMInstrInfo::tk_CMN_REG || k == ARMInstrInfo::tk_CMP_HIREG;
    if (in.Cond() != 0xE)
        return false;
    return (k >= ARMInstrInfo::ak_SUB_REG_LSL_IMM_S && k <= ARMInstrInfo::ak_SUB_IMM_S)
        || (k >= ARMInstrInfo::ak_RSB_REG_LSL_IMM_S && k <= ARMInstrInfo::ak_RSB_IMM_S)
        || (k >= ARMInstrInfo::ak_ADD_REG_LSL_IMM_S && k <= ARMInstrInfo::ak_ADD_IMM_S)
        || (k >= ARMInstrInfo::ak_CMP_REG_LSL_IMM && k <= ARMInstrInfo::ak_CMP_IMM)
        || (k >= ARMInstrInfo::ak_CMN_REG_LSL_IMM && k <= ARMInstrInfo::ak_CMN_IMM);
}

bool Compiler::LazySafe(const FetchedInstr& in)
{
    // pending flags may stay pending over this instruction: compiled, reads no flags (or is an immediate branch,
    // which checks them on the host's flags) and only touches NZCV/RCPSR in ways the emitter's hook sees
    const u16 k = in.Info.Kind;
    if (!CanCompile(Thumb, k))
        return false;
    if (Thumb)
    {
        if (k == ARMInstrInfo::tk_BCOND || k == ARMInstrInfo::tk_B)
            return true;
        if (LoopMode && !LoopNoXfer && (k == ARMInstrInfo::tk_PUSH || k == ARMInstrInfo::tk_POP || k == ARMInstrInfo::tk_LDMIA
            || k == ARMInstrInfo::tk_STMIA))
            return true;   // (in a LoopMode block only one register, not PC: a single access, LoopBlock)
        return k < ARMInstrInfo::tk_PUSH && !(in.Info.ReadFlags & 0xF);
    }
    if ((k == ARMInstrInfo::ak_B || k == ARMInstrInfo::ak_BL) && in.Cond() != 0xF)
        return true;
    if (in.Cond() < 0xE || (in.Info.ReadFlags & 0xF))
        return false;
    return k < ARMInstrInfo::ak_SMLAxy || k == ARMInstrInfo::ak_CLZ
        || (k >= ARMInstrInfo::ak_STR_REG_LSL && k <= ARMInstrInfo::ak_LDRSH_POST_IMM && !(k >= ARMInstrInfo::ak_LDRD_REG && k <= ARMInstrInfo::ak_STRD_POST_IMM));
}

void Compiler::Comp_ExitTo(bool known, u32 knownR15, bool thumbAfter, bool storeR15)
{
    if (!LinkBlocks)
    {
        QuickTailCall(X0, ARM_Ret);
        return;
    }

    // RCPSR as in memory (nothing in this block changed it: CPSR is in memory at every block's entry) needs no store
    const int c = (OptExitStub && !CPSRDirty) ? 0 : 1;

    if (!known && LastJumpViaFunc && OptDynCache)
    {
        // DYNCACHE: the target's key (address | T, in W4) against the one this exit learnt; the same: ExitCheck and
        // the slot, linked to that block; else DynExitA, or the first time, ExitCheck and back to the loop asking
        // ARM_Dispatch to link the slot (Link learns the key then)
        u32* litRW = nullptr;
        u8* litRX = nullptr;
        FixupBranch learnt;
        {
            // ldr w1, <key>: the key word comes after the slot, below
            litRW = (u32*)GetWriteableRWPtr();
            litRX = (u8*)GetRXPtr();
            Write32(0x18000000 | 1);
        }
        CMP(W4, W1);
        FixupBranch miss = B(CC_NEQ);
        BL(ExitCheck[Num][c]);
        u8* slot = GetWriteableRWPtr();
        u8* slotRX = (u8*)GetRXPtr();
        SwapCodeRegion();
        u8* learnPath = (u8*)GetRXPtr();
        SwapCodeRegion();
        B(learnPath);
        u8* keyRX = (u8*)GetRXPtr();
        Write32(2);   // (no key has bit 1 set without bit 0: a Thumb key has bit 0, an ARM one neither)
        *litRW |= (u32)((keyRX - litRX) / 4) << 5;
        SetJumpTarget(miss);
        CMP(W1, 2);
        FixupBranch learn = B(CC_EQ);
        B(DynExitA[Num][c]);
        SetJumpTarget(learn);
        BL(ExitCheck[Num][c]);
        B(learnPath);
        LinkSlots[(u32)(slotRX - GetRXBase())] = {*(u32*)slot, 0, Num, (u32)(keyRX - GetRXBase())};

        // the learn path (the slot's until linked, and the first miss's): link the slot to the block the loop
        // dispatches next
        SwapCodeRegion();
        MOVP2R(X16, slotRX);
        MOVP2R(X17, &melonds_jit_link[0]);
        STP(INDEX_SIGNED, X16, RCPU, X17, 0);
        QuickTailCall(X16, ARM_Ret);
        FlushIcacheSection(learnPath, (u8*)GetRXPtr());
        SwapCodeRegion();
        return;
    }

    if (!known)
    {
        B((LastJumpViaFunc ? DynExitA : DynExit)[Num][c]);
        return;
    }

    // A loop back to this block's own start (with R15 in memory still the block's: nothing in it stores R15, so
    // it is the one its entry had): ExitCheck's work inline, then the slot, linked from the start, and no R15
    // store on the way round. Back to the loop stores R15 first.
    const bool selfLoop = OptSelfLoop && storeR15 && !R15Stored && knownR15 == BlockEntryR15 && thumbAfter == Thumb;
    // the pending flags into RCPSR, on a way out of the loop
    auto flagsOut = [&]()
    {
        if (ExitFlagsPending)
        {
            MRS(X17, FIELD_NZCV);
            ANDI2R(RCPSR, RCPSR, 0x0FFFFFFF);
            ORR(RCPSR, RCPSR, W17);
        }
    };
    FixupBranch stop, late;
    if (selfLoop)
    {
        LDR(INDEX_UNSIGNED, W0, RCPU, offsetof(ARM, StopExecution));
        stop = CBNZ(W0);
        ARM64Reg ts = LoopMode && LoopTsReg != INVALID_REG ? LoopTsReg : X16;
        if (ts == X16)
            MOVP2R(X16, Num ? &NDS.ARM7Timestamp : &NDS.ARM9Timestamp);
        LDP(INDEX_SIGNED, X17, X0, ts, 0);
        Write32(0x8B200000 | (28 << 16) | (6 << 13) | (17 << 5) | 17);   // add x17, x17, w28, sxtw
        STR(INDEX_UNSIGNED, X17, ts, 0);
        MOVI2R(RCycles, 0);
        if (LoopMode && !LoopNoSigned)
        {
            // Timestamp >= Target without touching NZCV (both far below 2^63): bit 63 of their difference
            SUB(X0, X17, X0);
            late = TBZ(X0, 63);
        }
        else
        {
            CMP(X17, X0);
            late = B(CC_HS);
        }
        if (c && !ExitLazyLoop)
            STR(INDEX_UNSIGNED, RCPSR, RCPU, offsetof(ARM, CPSR));
    }
    else
    {
        // the checks (ExitCheck), then the slot: a B to its link path in the far region, until ARM_Dispatch links
        // it. With storeR15, ExitCheckPC first stores the R15 in the word after the slot.
        BL(storeR15 ? ExitCheckPC[Num][c] : ExitCheck[Num][c]);
    }
    u8* slot = GetWriteableRWPtr();
    u8* slotRX = (u8*)GetRXPtr();
    SwapCodeRegion();
    u8* linkPath = (u8*)GetRXPtr();
    SwapCodeRegion();
    B(linkPath);
    if (storeR15 && !selfLoop)
        Write32(knownR15);   // (data, never executed: the slot before it is a B)
    LinkSlots[(u32)(slotRX - GetRXBase())] = {*(u32*)slot, knownR15, Num | (thumbAfter ? 2u : 0u)};
    if (selfLoop)
    {
        // linked now, as Link would (UnlinkBlock puts the link path back when the block goes); in LoopMode past
        // the entry's register loads, with the registers where they are
        const u8* entry = LoopMode ? LoopBodyRX : BlockStartRX + EntrySkip[Num];
        *(u32*)slot = 0x14000000 | ((u32)((entry - slotRX) / 4) & 0x3FFFFFF);
        LinkedTo[(u32)(BlockStartRX - GetRXBase())].push_back((u32)(slotRX - GetRXBase()));
        SetJumpTarget(stop);
        SetJumpTarget(late);
        flagsOut();
        if (LoopMode)
            RegCache.PrepareExit();
        MOVI2R(W0, knownR15);
        STR(INDEX_UNSIGNED, W0, RCPU, offsetof(ARM, R[15]));
        QuickTailCall(X16, ARM_Ret);
    }

    // the link path: ask ARM_Dispatch to link the slot to the block the loop dispatches next, then back to it
    SwapCodeRegion();
    if (selfLoop)
    {
        flagsOut();
        if (LoopMode)
            RegCache.PrepareExit();
        MOVI2R(W0, knownR15);   // (not stored on the way here)
        STR(INDEX_UNSIGNED, W0, RCPU, offsetof(ARM, R[15]));
    }
    MOVP2R(X16, slotRX);
    MOVP2R(X17, &melonds_jit_link[0]);
    STP(INDEX_SIGNED, X16, RCPU, X17, 0);
    QuickTailCall(X16, ARM_Ret);
    FlushIcacheSection(linkPath, (u8*)GetRXPtr());   // (the far region's code isn't in CompileBlock's flush)
    SwapCodeRegion();
}

void Compiler::Gen_ExitStubs(int num)
{
    // ExitCheck (a BL from an exit with a known target): what ARMv5/ARMv4::Execute's loop does after a block.
    // StopExecution (an IRQ, a halt, an idle loop) is the loop's to handle; otherwise Timestamp += Cycles,
    // Cycles = 0, and on (a return to the exit's slot) while Timestamp < Target. Back to the loop is a return
    // to ARM_Ret, which keeps the return stack in step.
    u64* ts = num ? &NDS.ARM7Timestamp : &NDS.ARM9Timestamp;   // its Target is the next u64

    // the shared part: Timestamp += Cycles, Cycles = 0, to *stop/*late when the loop has to take over
    auto checks = [&](FixupBranch& stop, FixupBranch& late)
    {
        LDR(INDEX_UNSIGNED, W0, RCPU, offsetof(ARM, StopExecution));
        stop = CBNZ(W0);
        MOVP2R(X16, ts);
        LDP(INDEX_SIGNED, X17, X0, X16, 0);
        if (OptExitStub)
            Write32(0x8B200000 | (28 << 16) | (6 << 13) | (17 << 5) | 17);   // add x17, x17, w28, sxtw
        else
        {
            SXTW(X1, RCycles);
            ADD(X17, X17, X1);
        }
        STR(INDEX_UNSIGNED, X17, X16, 0);
        MOVI2R(RCycles, 0);
        CMP(X17, X0);
        late = B(CC_HS);
    };
    // back to the loop from a BL'd stub: x30 = ARM_Ret from a literal, and a return there
    auto retToLoop = [&]()
    {
        const bool pad = ((uintptr_t)GetRXPtr() + 8) & 7;
        Write32(0x58000000 | ((pad ? 3 : 2) << 5) | 30);   // ldr x30, <the literal below>
        RET();
        if (pad)
            Write32(0xD503201F);
        const u64 ret = (u64)(uintptr_t)ARM_Ret;
        Write32((u32)ret);
        Write32((u32)(ret >> 32));
    };

    StubsStart[num * 2] = GetRXPtr();
    if (!OptExitStub)
    {
        ExitCheck[num][0] = ExitCheck[num][1] = GetRXPtr();
        FixupBranch stop, late;
        checks(stop, late);
        STR(INDEX_UNSIGNED, RCPSR, RCPU, offsetof(ARM, CPSR));   // (the next block reads it from memory)
        RET();
        SetJumpTarget(stop);
        SetJumpTarget(late);
        MOVP2R(X30, (void*)ARM_Ret);
        RET();
    }
    else
    {
        for (int c = 1; c >= 0; c--)
        {
            // ExitCheckPC: R15 from the word after the exit's slot (x30 points to the slot), then ExitCheck
            ExitCheckPC[num][c] = GetRXPtr();
            LDR(INDEX_UNSIGNED, W0, X30, 4);
            STR(INDEX_UNSIGNED, W0, RCPU, offsetof(ARM, R[15]));
            ExitCheck[num][c] = GetRXPtr();
            FixupBranch stop, late;
            checks(stop, late);
            if (c)
                STR(INDEX_UNSIGNED, RCPSR, RCPU, offsetof(ARM, CPSR));   // (the next block reads it from memory)
            RET();
            SetJumpTarget(stop);
            SetJumpTarget(late);
            retToLoop();
        }
    }

    // DynExit (a B from an exit whose target is only known at run time, in R15 and the CPSR's T bit): the same
    // checks, then the block from FastBlockLookup as the loop finds it: instrAddr = R15 - (Thumb ? 2 : 4); outside
    // FastBlockLookupStart/Size, back to the loop (it sets the region up); the block is
    // FastBlockLookup[(instrAddr - Start) / 2] when that entry's upper half is (instrAddr | Num), else back (to
    // compile it)
    StubsStart[num * 2 + 1] = GetRXPtr();
    DynExitLiteral = OptExitStub;
    for (int a = 0; a < (OptDynAddr ? 2 : 1); a++)
    for (int c = 1; c >= (OptExitStub ? 0 : 1); c--)
    {
        (a ? DynExitA : DynExit)[num][c] = GetRXPtr();
        FixupBranch stop, late;
        checks(stop, late);
        if (c)
            STR(INDEX_UNSIGNED, RCPSR, RCPU, offsetof(ARM, CPSR));

        if (!a)
        {
            LDR(INDEX_UNSIGNED, W0, RCPU, offsetof(ARM, R[15]));
            UBFX(W1, RCPSR, 5, 1);
        }
        FixupBranch outside;
        if (OptExitStub)
        {
            static_assert(offsetof(ARM, FastBlockLookupSize) == offsetof(ARM, FastBlockLookupStart) + 4, "lookup");
            if (a)
                ANDI2R(W0, W4, ~1);   // (R15 - (Thumb ? 2 : 4), as the JumpTo function left it, | 1 for Thumb)
            else
            {
                SUB(W0, W0, 4);
                ADD(W0, W0, W1, ArithOption(W1, ST_LSL, 1));
            }
            LDP(INDEX_SIGNED, W16, W1, RCPU, offsetof(ARM, FastBlockLookupStart));
            SUB(W17, W0, W16);
            CMP(W17, W1);
            outside = B(CC_HS);
        }
        else
        {
            MOVI2R(W2, 4);
            SUB(W1, W2, W1, ArithOption(W1, ST_LSL, 1));
            SUB(W0, W0, W1);
            LDR(INDEX_UNSIGNED, W16, RCPU, offsetof(ARM, FastBlockLookupStart));
            SUB(W17, W0, W16);
            LDR(INDEX_UNSIGNED, W16, RCPU, offsetof(ARM, FastBlockLookupSize));
            CMP(W17, W16);
            outside = B(CC_HS);
        }
        LDR(INDEX_UNSIGNED, X16, RCPU, offsetof(ARM, FastBlockLookup));
        LSR(W17, W17, 1);
        LDR(X16, X16, ArithOption(X17, true));
        if (num)
            ORRI2R(W0, W0, 1);
        CMP(X0, X16, ArithOption(X16, ST_LSR, 32));
        FixupBranch miss = B(CC_NEQ);
        u32* lit = nullptr;
        if (OptExitStub)
        {
            // the blocks' code base (GetRXBase() once the constructor has moved it past the stubs): a literal
            // after this stub that the constructor fills in then
            lit = (u32*)GetWriteableRWPtr();
            Write32(0x58000000 | 17);   // ldr x17, <literal>: offset set below
        }
        else
        {
            // ... or four instructions that the constructor fills in then (MOVZ/MOVK into X17)
            DynExitBase[num][c] = (u32*)GetWriteableRWPtr();
            for (int i = 0; i < 4; i++)
                Write32(0xD503201F);
        }
        ADD(X16, X17, W16, ArithOption(W16));   // + the entry's offset (uxtw)
        BR(X16);
        SetJumpTarget(stop);
        SetJumpTarget(late);
        SetJumpTarget(outside);
        SetJumpTarget(miss);
        QuickTailCall(X16, ARM_Ret);
        if (lit)
        {
            if (((uintptr_t)GetRXPtr()) & 7)
                Write32(0xD503201F);
            u32*& base = (a ? DynExitBaseA : DynExitBase)[num][c];
            base = (u32*)GetWriteableRWPtr();
            *lit |= (u32)(((u8*)base - (u8*)lit) / 4) << 5;
            Write32(0);
            Write32(0);
        }
    }
    if (!OptExitStub)
    {
        DynExit[num][0] = DynExit[num][1];
        DynExitBase[num][0] = DynExitBase[num][1];
    }
}

void Compiler::Comp_FoldTakenExit(bool notTakenCycles)
{
    // A conditional immediate branch ending the block (FoldCondExit), its taken way: what the block's end does
    // for it, here. The block's constant cycles are known: the not taken way's (Comp_AddCycles_C(true), when
    // notTakenCycles) are the last to come, and both ways add all of them.
    const s32 c = Num ? NDS.ARM7MemTimings[CurInstr.CodeCycles][Thumb ? 1 : 3]
        : ((R15 & 0x2) ? 0 : CurInstr.CodeCycles);
    const u32 total = ConstantCycles + (notTakenCycles ? c : 0) + FoldJumpCycles;
    const bool self = OptSelfLoop && LinkBlocks && JumpR15Deferred && !R15Stored && LastJumpR15 == BlockEntryR15
        && LastJumpThumb == Thumb;
    if (!(LoopMode && self))
    {
        // (the stores the block's end makes: its RegCache.Flush, or in LoopMode PrepareExit)
        BitSet16 dirty(RegCache.DirtyRegs);
        for (int reg : dirty)
            SaveReg(reg, RegCache.Mapping[reg]);
    }
    if (total)
        ADD(RCycles, RCycles, total);
    Comp_Exit(true, LastJumpR15, LastJumpThumb, JumpR15Deferred);
}

bool Compiler::LoopBlock(FetchedInstr instrs[], int instrsCount)
{
    // LoopMode: the block ends in an immediate branch back to its own start (the self loop exit, inline), and
    // nothing in it unloads guest registers or needs R15 in one: compiled instructions only (no interpreter), no
    // block transfers, MSR/MRS or jumps through registers, no R15 operand, no branch followed when taken (its
    // R15 store); single memory accesses keep their registers loaded round a slow call (PushRegs, no unloading)
    if (!OptLoopRegs || !LinkBlocks)
        return false;
    const FetchedInstr& last = instrs[instrsCount - 1];
    u32 target;
    if (Thumb)
    {
        if (last.Info.Kind == ARMInstrInfo::tk_BCOND)
            target = last.Addr + 4 + ((s32)(last.Instr << 24) >> 23);
        else if (last.Info.Kind == ARMInstrInfo::tk_B)
            target = last.Addr + 4 + ((s32)((last.Instr & 0x7FF) << 21) >> 20);
        else
            return false;
    }
    else
    {
        if ((last.Info.Kind != ARMInstrInfo::ak_B && last.Info.Kind != ARMInstrInfo::ak_BL) || last.Cond() == 0xF)
            return false;
        target = last.Addr + 8 + ((s32)(last.Instr << 8) >> 6);
    }
    if (target != instrs[0].Addr || (last.BranchFlags & (branch_FollowCondTaken | branch_FollowCondNotTaken)))
        return false;
    for (int i = 0; i < instrsCount; i++)
    {
        const FetchedInstr& in = instrs[i];
        const u16 k = in.Info.Kind;
        if (!CanCompile(Thumb, k) || (in.BranchFlags & branch_FollowCondTaken))
            return false;
        const bool immBranch = Thumb ? (k == ARMInstrInfo::tk_BCOND || k == ARMInstrInfo::tk_B)
            : ((k == ARMInstrInfo::ak_B || k == ARMInstrInfo::ak_BL) && in.Cond() != 0xF);
        if (((in.Info.SrcRegs | in.Info.DstRegs) & (1 << 15)) && !immBranch)
            return false;
        // (a Thumb block transfer of one register, PC not among them, is a single access when the register is
        // loaded, as all are here: Comp_MemAccessBlock's first case)
        const bool single = Thumb && !LoopNoXfer && __builtin_popcount((in.Instr & 0xFF)
            | (((k == ARMInstrInfo::tk_PUSH || k == ARMInstrInfo::tk_POP) && (in.Instr & 0x100)) ? 0x100 : 0)) == 1;
        if (Thumb ? (((k == ARMInstrInfo::tk_PUSH || k == ARMInstrInfo::tk_POP || k == ARMInstrInfo::tk_LDMIA
                || k == ARMInstrInfo::tk_STMIA) && !(single && !(in.Info.DstRegs & (1 << 15))))
                || k == ARMInstrInfo::tk_BL_LONG_1 || k == ARMInstrInfo::tk_BL_LONG_2)
            : (k == ARMInstrInfo::ak_LDM || k == ARMInstrInfo::ak_STM || k == ARMInstrInfo::ak_MSR_IMM
                || k == ARMInstrInfo::ak_MSR_REG || k == ARMInstrInfo::ak_MRS || k == ARMInstrInfo::ak_BLX_IMM))
            return false;
    }
    return true;
}

void Compiler::Comp_EntryPrologue()
{
    // The entry the runtime dispatches to: x26 = the CPU's fast memory base, in EntrySkip[Num] bytes (the same for
    // all its blocks). Exits that go straight on into a block (link slots, DynExit) enter past it: x26 is
    // callee-saved and only blocks of the same CPU set it, so it still holds the base there.
    const u64 base = (u64)(uintptr_t)(Num == 0 ? NDS.JIT.Memory.FastMem9Start : NDS.JIT.Memory.FastMem7Start);
    Write32(0xD2800000 | ((u32)(base & 0xFFFF) << 5) | 26);                          // movz x26, #.., lsl #0
    for (int hw = 1; hw < 4; hw++)
        if ((base >> (16 * hw)) & 0xFFFF)
            Write32(0xF2800000 | (hw << 21) | ((u32)((base >> (16 * hw)) & 0xFFFF) << 5) | 26);   // movk x26, #.., lsl #16*hw
}

void Compiler::Link(u8* slotRX, ARM* cpu, u8* entry)
{
    entry += EntrySkip[cpu->Num];   // (past the entry prologue)
    const u32 off = (u32)(slotRX - GetRXBase());
    auto it = LinkSlots.find(off);
    if (it == LinkSlots.end())
        return;
    if (it->second.lit)
    {
        // a DYNCACHE slot: it learns the key of the block it goes to, the one the loop dispatches now
        if (it->second.num != cpu->Num)
            return;
        const bool thumb = cpu->CPSR & 0x20;
        const u32 key = (cpu->R[15] - (thumb ? 2 : 4)) | (thumb ? 1 : 0);
        NDS.JIT.JitEnableWrite();
        *(u32*)(RWBase() + it->second.lit) = key;
        NDS.JIT.JitEnableExecute();
    }
    else if (it->second.r15 != cpu->R[15] || it->second.num != (cpu->Num | ((cpu->CPSR & 0x20) ? 2u : 0u)))
        return;
    const s64 d = ((s64)(entry - GetRXBase()) - (s64)off) / 4;
    if (d < -(1 << 25) || d >= (1 << 25))
        return;
    NDS.JIT.JitEnableWrite();
    u32* slot = (u32*)(RWBase() + off);
    *slot = 0x14000000 | ((u32)d & 0x3FFFFFF);
    NDS.JIT.JitEnableExecute();
    FlushIcacheSection((u8*)slotRX, (u8*)slotRX + 4);
    LinkedTo[(u32)(entry - EntrySkip[cpu->Num] - GetRXBase())].push_back(off);   // (keyed by the block's entry)
}

void Compiler::UnlinkBlock(JitBlockEntry entry)
{
    auto it = LinkedTo.find((u32)((u8*)entry - GetRXBase()));
    if (it == LinkedTo.end())
        return;
    NDS.JIT.JitEnableWrite();
    for (u32 off : it->second)
    {
        auto s = LinkSlots.find(off);
        if (s == LinkSlots.end())
            continue;
        *(u32*)(RWBase() + off) = s->second.orig;
        FlushIcacheSection(GetRXBase() + off, GetRXBase() + off + 4);
    }
    NDS.JIT.JitEnableExecute();
    LinkedTo.erase(it);
}

extern "C" void melonds_jit_link_pending(ARM* cpu, u8* entry)
{
    u8* slot = (u8*)(uintptr_t)melonds_jit_link[0];
    ARM* from = (ARM*)(uintptr_t)melonds_jit_link[1];
    melonds_jit_link[0] = 0;
    if (from == cpu)
        cpu->NDS.JIT.JITCompiler.Link(slot, cpu, entry);
}

JitBlockEntry Compiler::CompileBlock(ARM* cpu, bool thumb, FetchedInstr instrs[], int instrsCount, bool hasMemInstr)
{
    if (JitMemMainSize - GetCodeOffset() < 1024 * 16)
    {
        Log(LogLevel::Debug, "JIT near memory full, resetting...\n");
        NDS.JIT.ResetBlockCache();
    }
    if ((JitMemMainSize +  JitMemSecondarySize) - OtherCodeRegion < 1024 * 8)
    {
        Log(LogLevel::Debug, "JIT far memory full, resetting...\n");
        NDS.JIT.ResetBlockCache();
    }

    JitBlockEntry res = (JitBlockEntry)GetRXPtr();
    const ptrdiff_t farStart = OtherCodeRegion;
    BlockStartRX = (u8*)res;
    BlockEntryR15 = instrs[0].Addr + (thumb ? 2 : 4);
    R15Stored = false;
    PendingFlags = false;
    LoopFlagsWritten = 0;
    LoopFlagsEarlyRead = false;

    Thumb = thumb;
    Num = cpu->Num;
    CurCPU = cpu;
    ConstantCycles = 0;
    RegCache = RegisterCache<Compiler, ARM64Reg>(this, instrs, instrsCount, true);
    CPSRDirty = false;
    InvalidateHostFlags();

    KnownCodeValid = false;
    if (OptFastEntry)
        Comp_EntryPrologue();
    else if (hasMemInstr)
        MOVP2R(RMemBase, Num == 0 ? NDS.JIT.Memory.FastMem9Start : NDS.JIT.Memory.FastMem7Start);

    LoopMode = LoopBlock(instrs, instrsCount);
    if (LoopMode)
    {
        // every guest register the block uses in a host register from here on, none ever unloaded; all count as
        // dirty, so every way out of the block stores them (their memory copies go stale round the loop)
        u16 used = 0, written = 0;
        for (int i = 0; i < instrsCount; i++)
        {
            used |= instrs[i].Info.SrcRegs | instrs[i].Info.DstRegs;
            written |= instrs[i].Info.DstRegs;
        }
        for (int reg : BitSet16(used & 0x7FFF))
            RegCache.LoadRegister(reg, true);
        RegCache.DirtyRegs = written & 0x7FFF;
        // a callee-saved host register left free: the Timestamp's address for the loop's check
        LoopTsReg = INVALID_REG;
        for (int r = W25; r >= W19 && !LoopNoTs; r--)
            if (!(RegCache.NativeRegsUsed & (1u << r)))
            {
                LoopTsReg = EncodeRegTo64((ARM64Reg)r);
                MOVP2R(LoopTsReg, Num ? &NDS.ARM7Timestamp : &NDS.ARM9Timestamp);
                break;
            }
        LoopBodyRX = (u8*)GetRXPtr();
        if (OptLazyFlags)
            CPSRDirty = true;   // (the way round may leave RCPSR out of memory: every exit stores it)
    }

    for (int i = 0; i < instrsCount; i++)
    {
        CurInstr = instrs[i];
        R15 = CurInstr.Addr + (Thumb ? 4 : 8);
        CodeRegion = R15 >> 24;
        LastJumpKnown = false;
        JumpR15Deferred = false;
        LastJumpViaFunc = false;

        CompileFunc comp = Thumb
            ? T_Comp[CurInstr.Info.Kind]
            : A_Comp[CurInstr.Info.Kind];

        Exit = i == (instrsCount - 1) || (CurInstr.BranchFlags & branch_FollowCondNotTaken);

        const u16 k0 = CurInstr.Info.Kind;
        if (LoopMode && (CurInstr.Info.ReadFlags & 0xF) && LoopFlagsWritten != 0xF)
            LoopFlagsEarlyRead = true;
        if (PendingFlags && DropsPendingFlags(CurInstr))
            PendingFlags = false;   // (this instruction puts all four in RCPSR, by the same way, before anything
                                    // can read them: the pending ones would only be overwritten)
        if (PendingFlags && !LazySafe(CurInstr))
            FlushFlags();

        //printf("%x instr %x regs: r%x w%x n%x flags: %x %x %x\n", R15, CurInstr.Instr, CurInstr.Info.SrcRegs, CurInstr.Info.DstRegs, CurInstr.Info.ReadFlags, CurInstr.Info.NotStrictlyNeeded, CurInstr.Info.WriteFlags, CurInstr.SetFlags);

        bool isConditional = Thumb ? CurInstr.Info.Kind == ARMInstrInfo::tk_BCOND : CurInstr.Cond() < 0xE;
        const bool isLast = i == instrsCount - 1;
        const bool followCond = CurInstr.BranchFlags & (branch_FollowCondTaken | branch_FollowCondNotTaken);
        // OptExitPC: a constant jump's exit stores R15 itself (Comp_JumpTo leaves it) when the exit is sure to be
        // a known one: the taken way of a branch followed when not taken, or the block's end, unconditional or
        // (OptCondExit) with an exit each way
        ExitR15Deferrable = OptExitPC && LinkBlocks && ((CurInstr.BranchFlags & branch_FollowCondNotTaken)
            || (isLast && (!isConditional || (OptCondExit && !followCond))));
        // ... and so does the not-taken exit of a conditional immediate branch ending the block: nothing in
        // between reads R15 (no call), so it needn't be stored before it
        LastNotTakenR15Deferred = ExitR15Deferrable && OptCondExit && isLast && isConditional && !followCond && comp
            && (Thumb ? CurInstr.Info.Kind == ARMInstrInfo::tk_BCOND
                      : (CurInstr.Info.Kind == ARMInstrInfo::ak_B || CurInstr.Info.Kind == ARMInstrInfo::ak_BL));
        FoldCondExit = OptFoldExit && isLast && isConditional && !followCond && comp
            && (Thumb ? CurInstr.Info.Kind == ARMInstrInfo::tk_BCOND
                      : (CurInstr.Info.Kind == ARMInstrInfo::ak_B || CurInstr.Info.Kind == ARMInstrInfo::ak_BL));
        FoldActive = false;
        if (comp == NULL || (CurInstr.BranchFlags & branch_FollowCondTaken) || (isLast && (!CurInstr.Info.Branches() || isConditional)))
        {
            if (!LastNotTakenR15Deferred)
            {
                MOVI2R(W0, R15);
                STR(INDEX_UNSIGNED, W0, RCPU, offsetof(ARM, R[15]));
                R15Stored = true;
            }
            if (comp == NULL)
            {
                MOVI2R(W0, CurInstr.Instr);
                STR(INDEX_UNSIGNED, W0, RCPU, offsetof(ARM, CurInstr));
            }
            // (an ARM9 instruction's CodeCycles is read only by the interpreter, which a compiled one doesn't call)
            if (Num == 0 && (comp == NULL || !OptDead))
            {
                MOVI2R(W0, (s32)CurInstr.CodeCycles);
                STR(INDEX_UNSIGNED, W0, RCPU, offsetof(ARM, CodeCycles));
            }
        }

        if (comp == NULL)
        {
            SaveCycles();
            SaveCPSR();
            RegCache.Flush();
            KnownCodeValid = false;   // (the interpreter may jump)
            R15Stored = true;
        }
        else if (LoopMode)
        {
            // (RegCache.Prepare without its loading and unloading: everything is loaded)
            BitSet16 invalidated(RegCache.LiteralsLoaded & CurInstr.Info.DstRegs);
            for (int reg : invalidated)
                RegCache.UnloadLiteral(reg);
        }
        else if (OptDead && !Thumb && isConditional
            && (CurInstr.Info.Kind == ARMInstrInfo::ak_B || CurInstr.Info.Kind == ARMInstrInfo::ak_BL))
        {
            // a conditional B/BL "writes" R15, so the cache would load R15's value into a host register (the
            // instruction's old value, for the way it isn't taken) that nothing reads: the branch uses the constant
            const u16 dst = instrs[i].Info.DstRegs;
            instrs[i].Info.DstRegs &= ~(1 << 15);
            RegCache.Prepare(Thumb, i);
            instrs[i].Info.DstRegs = dst;
        }
        else
            RegCache.Prepare(Thumb, i);

        if (Thumb)
        {
            if (comp == NULL)
            {
                MOV(X0, RCPU);
                QuickCallFunction(X1, InterpretTHUMB[CurInstr.Info.Kind]);
            }
            else
            {
                (this->*comp)();
            }
        }
        else
        {
            u32 cond = CurInstr.Cond();
            if (CurInstr.Info.Kind == ARMInstrInfo::ak_BLX_IMM)
            {
                if (comp)
                    (this->*comp)();
                else
                {
                    MOV(X0, RCPU);
                    QuickCallFunction(X1, ARMInterpreter::A_BLX_IMM);
                }
            }
            else if (cond == 0xF)
            {
                Comp_AddCycles_C();
            }
            else
            {
                IrregularCycles = comp == NULL;

                FixupBranch skipExecute;
                const u32 epochBefore = FlagsEpoch, flagsBefore = HostFlagsValid();
                if (cond < 0xE)
                    skipExecute = CheckCondition(cond);

                if (comp == NULL)
                {
                    MOV(X0, RCPU);
                    QuickCallFunction(X1, InterpretARM[CurInstr.Info.Kind]);
                }
                else
                {
                    (this->*comp)();
                }

                Comp_BranchSpecialBehaviour(true);

                if (cond < 0xE && FoldCondExit)
                {
                    // the taken way's exit here, this way goes on to the not taken one
                    Comp_FoldTakenExit(IrregularCycles);
                    FoldActive = true;
                    SetJumpTarget(skipExecute);
                    if (IrregularCycles)
                        Comp_AddCycles_C(true);
                    Comp_BranchSpecialBehaviour(false);
                }
                else if (cond < 0xE)
                {
                    if (IrregularCycles || (CurInstr.BranchFlags & branch_FollowCondTaken))
                    {
                        FixupBranch skipNop = B();
                        SetJumpTarget(skipExecute);

                        if (IrregularCycles)
                            Comp_AddCycles_C(true);

                        Comp_BranchSpecialBehaviour(false);

                        SetJumpTarget(skipNop);
                    }
                    else
                    {
                        SetJumpTarget(skipExecute);
                    }

                    // past the join the host's flags are the guest's only where they are both ways
                    if (FlagsEpoch != epochBefore)
                    {
                        HostFlagsMask = flagsBefore & HostFlagsValid();
                        HostFlagsEpoch = FlagsEpoch;
                    }
                }

            }
        }

        if (comp == NULL)
        {
            LoadCycles();
            LoadCPSR();
        }
    }

    if (LoopMode && !(JumpR15Deferred && LastJumpKnown && !R15Stored && LastJumpR15 == BlockEntryR15
        && LastJumpThumb == Thumb))
        LoopMode = false;   // (not the loop LoopBlock expected after all: an ordinary end, all stored below)
    if (FoldActive)
    {
        // not taken (the taken way's exit is in the branch, Comp_FoldTakenExit)
        if (LoopMode)
            RegCache.PrepareExit();
        else
            RegCache.Flush();
        if (ConstantCycles)
            ADD(RCycles, RCycles, ConstantCycles);
        Comp_Exit(true, R15, Thumb, LastNotTakenR15Deferred);
    }
    else
    {
    if (!LoopMode)
        RegCache.Flush();

    if (ConstantCycles)
        ADD(RCycles, RCycles, ConstantCycles);
    {
        // the block's own end: on to the next instruction, or where its last instruction jumped (when constant)
        const FetchedInstr& last = instrs[instrsCount - 1];
        const bool cond = Thumb ? last.Info.Kind == ARMInstrInfo::tk_BCOND : last.Cond() < 0xE;
        if (!last.Info.Branches())
            Comp_Exit(true, R15, Thumb);
        else if (LastJumpKnown && !cond)
            Comp_Exit(true, LastJumpR15, LastJumpThumb, JumpR15Deferred);
        else if (LastJumpKnown && OptCondExit
            && !(last.BranchFlags & (branch_FollowCondTaken | branch_FollowCondNotTaken)))
        {
            // a conditional branch with a constant target: both ways are known. The condition is checked again
            // (nothing since it changed the guest's flags; the host's still hold them when they did), and each
            // way gets its own exit. R15 in memory is already right both ways (the taken way's Comp_JumpTo stored
            // the target, the other the instruction's R15 before it).
            const u32 c = Thumb ? (last.Instr >> 8) & 0xF : last.Cond();
            FixupBranch notTaken = CheckCondition(c);
            Comp_Exit(true, LastJumpR15, LastJumpThumb, JumpR15Deferred);
            SetJumpTarget(notTaken);
            if (LoopMode)
                RegCache.PrepareExit();
            Comp_Exit(true, R15, Thumb, LastNotTakenR15Deferred);
        }
        else
        {
            if (cond)
                LastJumpViaFunc = false;   // (W4 is the jump's only on the way it was taken)
            Comp_Exit(false, 0, Thumb);
        }
    }
    }

    PendingFlags = false;   // (every way out has put them in RCPSR)
    FlushIcache();

    if (PerfMap)
    {
        DumpBlock(Num ? "mj7" : "mj9", instrs[0].Addr, (const u8*)res, (const u8*)GetRXPtr());
        DumpBlock(Num ? "mj7f" : "mj9f", instrs[0].Addr, GetRXBase() + farStart, GetRXBase() + OtherCodeRegion);
    }

    return res;
}

void Compiler::Reset()
{
    LoadStorePatches.clear();
    LinkSlots.clear();
    LinkedTo.clear();
    melonds_jit_link[0] = 0;

    SetCodePtr(0);
    OtherCodeRegion = JitMemMainSize;

    const u32 brk_0 = 0xD4200000;

    for (int i = 0; i < (JitMemMainSize + JitMemSecondarySize) / 4; i++)
        *(((u32*)GetRWPtr()) + i) = brk_0;
}

void Compiler::Comp_AddCycles_C(bool forceNonConstant)
{
    s32 cycles = Num ?
        NDS.ARM7MemTimings[CurInstr.CodeCycles][Thumb ? 1 : 3]
        : ((R15 & 0x2) ? 0 : CurInstr.CodeCycles);

    if (forceNonConstant)
        ConstantCycles += cycles;
    else if (!Thumb && CurInstr.Cond() < 0xE)
        ADD(RCycles, RCycles, cycles);
    else
        ConstantCycles += cycles;   // (an unconditional instruction's: added with the block's others)
}

void Compiler::Comp_AddCycles_CI(u32 numI)
{
    IrregularCycles = true;

    s32 cycles = (Num ?
        NDS.ARM7MemTimings[CurInstr.CodeCycles][Thumb ? 0 : 2]
        : ((R15 & 0x2) ? 0 : CurInstr.CodeCycles)) + numI;

    if (Thumb || CurInstr.Cond() == 0xE)
        ConstantCycles += cycles;
    else
        ADD(RCycles, RCycles, cycles);
}

void Compiler::Comp_AddCycles_CI(u32 c, ARM64Reg numI, ArithOption shift)
{
    IrregularCycles = true;

    s32 cycles = (Num ?
        NDS.ARM7MemTimings[CurInstr.CodeCycles][Thumb ? 0 : 2]
        : ((R15 & 0x2) ? 0 : CurInstr.CodeCycles)) + c;

    ADD(RCycles, RCycles, cycles);
    if (Thumb || CurInstr.Cond() >= 0xE)
        ConstantCycles += cycles;
    else
        ADD(RCycles, RCycles, cycles);
}

void Compiler::Comp_AddCycles_CDI()
{
    if (Num == 0)
        Comp_AddCycles_CD();
    else
    {
        IrregularCycles = true;

        s32 cycles;

        s32 numC = NDS.ARM7MemTimings[CurInstr.CodeCycles][Thumb ? 0 : 2];
        s32 numD = CurInstr.DataCycles;

        if ((CurInstr.DataRegion >> 24) == 0x02) // mainRAM
        {
            if (CodeRegion == 0x02)
                cycles = numC + numD;
            else
            {
                numC++;
                cycles = std::max(numC + numD - 3, std::max(numC, numD));
            }
        }
        else if (CodeRegion == 0x02)
        {
            numD++;
            cycles = std::max(numC + numD - 3, std::max(numC, numD));
        }
        else
        {
            cycles = numC + numD + 1;
        }
        
        if (!Thumb && CurInstr.Cond() < 0xE)
            ADD(RCycles, RCycles, cycles);
        else
            ConstantCycles += cycles;
    }
}

void Compiler::Comp_AddCycles_CD()
{
    u32 cycles = 0;
    if (Num == 0)
    {
        s32 numC = (R15 & 0x2) ? 0 : CurInstr.CodeCycles;
        s32 numD = CurInstr.DataCycles;

        //if (DataRegion != CodeRegion)
            cycles = std::max(numC + numD - 6, std::max(numC, numD));

        IrregularCycles = cycles != numC;
    }
    else
    {
        s32 numC = NDS.ARM7MemTimings[CurInstr.CodeCycles][Thumb ? 0 : 2];
        s32 numD = CurInstr.DataCycles;

        if ((CurInstr.DataRegion >> 24) == 0x02)
        {
            if (CodeRegion == 0x02)
                cycles += numC + numD;
            else
                cycles += std::max(numC + numD - 3, std::max(numC, numD));
        }
        else if (CodeRegion == 0x02)
        {
            cycles += std::max(numC + numD - 3, std::max(numC, numD));
        }
        else
        {
            cycles += numC + numD;
        }

        IrregularCycles = true;
    }

    if ((!Thumb && CurInstr.Cond() < 0xE) && IrregularCycles)
        ADD(RCycles, RCycles, cycles);
    else
        ConstantCycles += cycles;
}

}
