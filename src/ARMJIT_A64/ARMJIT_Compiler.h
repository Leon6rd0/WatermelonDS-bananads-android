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

#ifndef ARMJIT_A64_COMPILER_H
#define ARMJIT_A64_COMPILER_H

#if defined(JIT_ENABLED) && defined(__aarch64__)

#include "../ARM.h"

#include "../dolphin/Arm64Emitter.h"

#include "../ARMJIT_Internal.h"
#include "../ARMJIT_RegisterCache.h"

#include <stdio.h>
#include <unordered_map>
#include <vector>

namespace melonDS
{
class ARMJIT;
const Arm64Gen::ARM64Reg RMemBase = Arm64Gen::X26;
const Arm64Gen::ARM64Reg RCPSR = Arm64Gen::W27;
const Arm64Gen::ARM64Reg RCycles = Arm64Gen::W28;
const Arm64Gen::ARM64Reg RCPU = Arm64Gen::X29;

struct Op2
{
    Op2()
    {}

    Op2(Arm64Gen::ARM64Reg rm) : IsImm(false)
    {
        Reg.Rm = rm;
        Reg.ShiftType = Arm64Gen::ST_LSL;
        Reg.ShiftAmount = 0;
    }

    Op2(u32 imm) : IsImm(true), Imm(imm)
    {}

    Op2(Arm64Gen::ARM64Reg rm, Arm64Gen::ShiftType st, int amount) : IsImm(false)
    {
        Reg.Rm = rm;
        Reg.ShiftType = st;
        Reg.ShiftAmount = amount;
    }

    Arm64Gen::ArithOption ToArithOption()
    {
        assert(!IsImm);
        return Arm64Gen::ArithOption(Reg.Rm, Reg.ShiftType, Reg.ShiftAmount);
    }

    bool IsSimpleReg()
    { return !IsImm && !Reg.ShiftAmount && Reg.ShiftType == Arm64Gen::ST_LSL; }
    bool ImmFits12Bit()
    { return IsImm && ((Imm & 0xFFF) == Imm); }
    bool IsZero()
    { return IsImm && !Imm; }

    bool IsImm;
    union
    {
        struct
        {
            Arm64Gen::ARM64Reg Rm;
            Arm64Gen::ShiftType ShiftType;
            int ShiftAmount;
        } Reg;
        u32 Imm;
    };
};

struct LoadStorePatch
{
    void* PatchFunc;
    s32 PatchOffset;
    u32 PatchSize;
    Arm64Gen::ARM64Reg AddrReg = Arm64Gen::W0;   // where the address is when not in W0 (the patch moves it there)
};

class Compiler : public Arm64Gen::ARM64XEmitter
{
public:
    typedef void (Compiler::*CompileFunc)();

    explicit Compiler(melonDS::NDS& nds);
    ~Compiler() override;

    void PushRegs(bool saveHiRegs, bool saveRegsToBeChanged, bool allowUnload = true);
    void PopRegs(bool saveHiRegs, bool saveRegsToBeChanged);

    Arm64Gen::ARM64Reg MapReg(int reg)
    {
        assert(RegCache.Mapping[reg] != Arm64Gen::INVALID_REG);
        return RegCache.Mapping[reg];
    }

    JitBlockEntry CompileBlock(ARM* cpu, bool thumb, FetchedInstr instrs[], int instrsCount, bool hasMemInstr);

    bool CanCompile(bool thumb, u16 kind);

    bool FlagsNZNeeded() const
    {
        return CurInstr.SetFlags & 0xC;
    }

    void Reset();

    void Comp_AddCycles_C(bool forceNonConstant = false);
    void Comp_AddCycles_CI(u32 numI);
    void Comp_AddCycles_CI(u32 c, Arm64Gen::ARM64Reg numI, Arm64Gen::ArithOption shift);
    void Comp_AddCycles_CD();
    void Comp_AddCycles_CDI();

    void MovePC();

    void LoadReg(int reg, Arm64Gen::ARM64Reg nativeReg);
    void SaveReg(int reg, Arm64Gen::ARM64Reg nativeReg);

    void LoadCPSR();
    void SaveCPSR(bool markClean = true);

    void LoadCycles();
    void SaveCycles();

    void Nop() {}

    void A_Comp_ALUTriOp();
    void A_Comp_ALUMovOp();
    void A_Comp_ALUCmpOp();

    void A_Comp_Mul();
    void A_Comp_Mul_Long();
    void A_Comp_Mul_Short();

    void A_Comp_Clz();

    void A_Comp_MemWB();
    void A_Comp_MemHD();

    void A_Comp_LDM_STM();
    
    void A_Comp_BranchImm();
    void A_Comp_BranchXchangeReg();

    void A_Comp_MRS();
    void A_Comp_MSR();

    void T_Comp_ShiftImm();
    void T_Comp_AddSub_();
    void T_Comp_ALUImm8();
    void T_Comp_ALU();
    void T_Comp_ALU_HiReg();
    void T_Comp_AddSP();
    void T_Comp_RelAddr();

    void T_Comp_MemReg();
    void T_Comp_MemImm();
    void T_Comp_MemRegHalf();
    void T_Comp_MemImmHalf();
    void T_Comp_LoadPCRel();
    void T_Comp_MemSPRel();

    void T_Comp_LDMIA_STMIA();
    void T_Comp_PUSH_POP();

    void T_Comp_BCOND();
    void T_Comp_B();
    void T_Comp_BranchXchangeReg();
    void T_Comp_BL_LONG_1();
    void T_Comp_BL_LONG_2();
    void T_Comp_BL_Merged();

    s32 Comp_MemAccessBlock(int rn, BitSet16 regs, bool store, bool preinc, bool decrement, bool usermode, bool skipLoadingRn);

    void Comp_Mul_Mla(bool S, bool mla, Arm64Gen::ARM64Reg rd, Arm64Gen::ARM64Reg rm, Arm64Gen::ARM64Reg rs, Arm64Gen::ARM64Reg rn);

    void Comp_Compare(int op, Arm64Gen::ARM64Reg rn, Op2 op2);
    void Comp_Logical(int op, bool S, Arm64Gen::ARM64Reg rd, Arm64Gen::ARM64Reg rn, Op2 op2);
    void Comp_Arithmetic(int op, bool S, Arm64Gen::ARM64Reg rd, Arm64Gen::ARM64Reg rn, Op2 op2);

    void Comp_RetriveFlags(bool retriveCV);

    // Which guest flags the host's NZCV still holds (N 8, Z 4, C 2, V 1): those of the last Comp_RetriveFlags,
    // while the emitter's FlagsEpoch hasn't moved since (no instruction that writes NZCV, no call, no fast memory
    // access, which may become a call when patched). CheckCondition branches on them directly then.
    u32 HostFlagsEpoch = 0;
    u32 HostFlagsMask = 0;
    u32 HostFlagsValid() const { return HostFlagsEpoch == FlagsEpoch ? HostFlagsMask : 0; }
    void InvalidateHostFlags() { HostFlagsMask = 0; }

    Arm64Gen::FixupBranch CheckCondition(u32 cond);

    void Comp_JumpTo(Arm64Gen::ARM64Reg addr, bool switchThumb, bool restoreCPSR = false);
    void Comp_JumpTo(u32 addr, bool forceNonConstantCycles = false);

    void A_Comp_GetOp2(bool S, Op2& op2);

    void Comp_RegShiftImm(int op, int amount, bool S, Op2& op2, Arm64Gen::ARM64Reg tmp = Arm64Gen::W0);
    void Comp_RegShiftReg(int op, bool S, Op2& op2, Arm64Gen::ARM64Reg rs);

    bool Comp_MemLoadLiteral(int size, bool signExtend, int rd, u32 addr);

    enum
    {
        memop_Writeback = 1 << 0,
        memop_Post = 1 << 1,
        memop_SignExtend = 1 << 2,
        memop_Store = 1 << 3,
        memop_SubtractOffset = 1 << 4
    };
    void Comp_MemAccess(int rd, int rn, Op2 offset, int size, int flags);

    // 0 = switch mode, 1 = stay arm, 2 = stay thumb
    void* Gen_JumpTo9(int kind);
    void* Gen_JumpTo7(int kind);

    void Comp_BranchSpecialBehaviour(bool taken);

    // Block linking: a block's exit does what ARMv5/ARMv4::Execute's JIT loop does between two blocks
    // (StopExecution, Timestamp += Cycles against Target) and goes on into the next block itself. An exit whose
    // target is known when compiling has a slot: a B that ARM_Dispatch patches to the target block once the loop
    // has dispatched it after this exit (melonds_jit_link, Link), and that UnlinkBlock puts back when the framework
    // retires or invalidates the target. Other exits look the next block up in FastBlockLookup.
    // storeR15: the exit's R15 isn't in memory yet; the exit stores it (ExitCheckPC, from the word after its slot)
    void Comp_Exit(bool known, u32 knownR15, bool thumbAfter, bool storeR15 = false);
    void Comp_ExitTo(bool known, u32 knownR15, bool thumbAfter, bool storeR15);
    void Gen_ExitStubs(int num);
    // [num][1]: the stubs store the CPSR before going on into the next block; [num][0] (OptExitStub, for exits
    // whose block left RCPSR as it is in memory) don't
    void* ExitCheck[2][2] = {};
    void* ExitCheckPC[2][2] = {};
    void* DynExit[2][2] = {};
    u32* DynExitBase[2][2] = {};
    void* DynExitA[2][2] = {};    // (OptDynAddr: DynExit with the next block's address in W4, from a JumpTo function)
    u32* DynExitBaseA[2][2] = {};
    bool OptDynAddr = true;       // NODYNADDR: the JumpTo functions leave the address in W4 and an exit after one
                                  // looks the block up from it (DynExitA)
    bool LastJumpViaFunc = false; // the instruction being compiled jumped through a JumpTo function
    bool OptDynCache = true;      // NODYNCACHE: such an exit keeps the last target it went to (its key: address | T)
                                  // in a word after a link slot it links to that block, like a known exit's
    const void* StubsStart[4] = {};   // ExitCheck9, DynExit9, ExitCheck7, DynExit7 (for the perf map)
    bool DynExitLiteral = false;  // DynExitBase is a u64 literal (OptExitStub), not four MOVZ/MOVK to fill in
    bool JumpR15Deferred = false; // this instruction's constant jump left storing R15 to its exit (OptExitPC)
    bool ExitR15Deferrable = false;       // ... which it may (CompileBlock decides per instruction)
    bool LastNotTakenR15Deferred = false; // the block's last instruction's R15 isn't stored before it (OptExitPC)
    void Link(u8* slotRX, ARM* cpu, u8* entry);
    void UnlinkBlock(JitBlockEntry entry);
    bool LastJumpKnown = false;   // the instruction being compiled jumped to a constant address (Comp_JumpTo(u32))
    u32 LastJumpR15 = 0;
    bool LastJumpThumb = false;
    struct LinkSlot { u32 orig; u32 r15; u32 num; u32 lit = 0; };   // num: the CPU's, | 2 when the target is Thumb
                                                              // code; lit: a DYNCACHE slot's key word, 0 otherwise
    std::unordered_map<u32, LinkSlot> LinkSlots;              // a slot's offset in code memory -> its link path's B
    std::unordered_map<u32, std::vector<u32>> LinkedTo;       // a block's entry offset -> the slots that jump to it
    bool LinkBlocks = true;       // MELONDS_JIT_NOLINK=1: every exit goes back to the loop, as melonDS's does

    // Code generation improvements (patch 0007), each on unless its MELONDS_JIT_NO* variable is set (or
    // MELONDS_JIT_OLDCODEGEN=1, which turns them all off). Read once, in the constructor.
    bool OptFastEntry = true;     // NOFASTENTRY: x26 set by a per-block entry prologue that linked exits skip
    bool OptCondExit = true;      // NOCONDEXIT: a conditional branch ending a block gets two known (linkable) exits
    bool OptMemAddr = true;       // NOMEMADDR: no copy of the base register for [rn] accesses
    bool OptCodeStores = true;    // NOCODESTORES: CodeRegion/CodeCycles/RegionCodeCycles stores deduplicated
    bool OptDead = true;          // NODEAD: no dead CLS/CLZ before ARM7 multiplies, ARM9 CodeCycles stores for
                                  // compiled instructions, or R15 loads for conditional branches
    bool OptExitStub = true;      // NOEXITSTUB: shorter exit stubs, and no CPSR store when RCPSR is unchanged
    bool OptExitPC = true;        // NOEXITPC: a constant exit's R15 stored by the exit stub, from a literal
    bool OptSelfLoop = true;      // NOSELFLOOP: an exit back to its own block's start does the checks inline
    bool OptLoopRegs = false;     // LOOPREGS=1 (off by default): a block that loops back to its own start keeps the guest registers
                                  // it uses in host registers round the loop (LoopMode)
    bool LoopNoTs = false, LoopNoSigned = false, LoopNoLazy = false, LoopNoXfer = false;   // (LOOPREGS's parts)
    bool LoopMode = false;        // the block being compiled does (LoopBlock decides)
    u8* LoopBodyRX = nullptr;     // ... where its loop goes back to: past the entry's loads
    bool LoopBlock(FetchedInstr instrs[], int instrsCount);
    bool OptFoldExit = true;      // NOFOLDEXIT: a conditional immediate branch ending a block takes its exits from
                                  // each way directly (no join, no second condition check, one cycle add each)
    bool FoldCondExit = false;    // the instruction being compiled is such a branch
    bool FoldActive = false;      // ... and has its taken way's exit already (Comp_FoldTakenExit)
    u32 FoldJumpCycles = 0;       // ... with the jump's cycles still to add
    void Comp_FoldTakenExit(bool notTakenCycles);
    bool OptLazyFlags = true;     // NOLAZYFLAGS: in a LoopMode block, an arithmetic instruction's flags stay in the
                                  // host's NZCV until something would change or read them (PendingFlags), and the
                                  // way round the loop leaves them out when the loop sets all four before reading any
    bool PendingFlags = false;    // the host's NZCV holds the guest's four flags, not yet in RCPSR
    bool ExitFlagsPending = false;    // (Comp_ExitTo: the self loop exit's check keeps NZCV, which has the pending
                                      // flags; its ways out put them in RCPSR)
    Arm64Gen::ARM64Reg LoopTsReg = Arm64Gen::INVALID_REG;   // LoopMode: a host register the block's guest registers
                                      // left free, holding the Timestamp's address for the loop's check
    bool ExitLazyLoop = false;    // (Comp_ExitTo: the self loop exit leaves the flags and the CPSR store out)
    void FlushFlags();
    void FlagsTouched() override;
    bool LazySafe(const FetchedInstr& in);
    bool DropsPendingFlags(const FetchedInstr& in);
    u32 LoopFlagsWritten = 0;     // LoopMode: an unconditional instruction has put all four flags in RCPSR (0xF)...
    bool LoopFlagsEarlyRead = false;  // ... or something read them before
    bool OptKeepFlags = true;     // NOKEEPFLAGS: a faulted fast memory access's call keeps the host's NZCV, so
                                  // the guest's flags held there stay valid across fast memory accesses
    u8* BlockStartRX = nullptr;   // the block being compiled: its entry
    u32 BlockEntryR15 = 0;        // ... the R15 exits into it store
    bool R15Stored = false;       // ... and whether its code so far stores R15 (or may: calls, the interpreter)
    u32 EntrySkip[2] = {0, 0};    // the entry prologue's size in bytes, per CPU (0 without OptFastEntry)
    void Comp_EntryPrologue();
    // CodeRegion/CodeCycles (ARM7) or RegionCodeCycles (ARM9) as this block last stored them on every path to here
    // (KnownCodeValid), so a constant jump storing the same values again can skip it
    bool KnownCodeValid = false;
    u64 KnownCodeValue = 0;
    bool Comp_KnownCodeStore(u64 value);
    u8* RWBase() { return GetWriteableRWPtr() - GetCodeOffset(); }

    // MELONDS_JIT_PERFMAP=1: /tmp/perf-<pid>.map for perf, and the blocks' code in /tmp/melonjit-<pid>.code
    void DumpBlock(const char* name, u32 addr, const u8* start, const u8* end);
    FILE* PerfMap = nullptr;
    FILE* CodeDump = nullptr;

    JitBlockEntry AddEntryOffset(u32 offset)
    {
        return (JitBlockEntry)(GetRXBase() + offset);
    }

    u32 SubEntryOffset(JitBlockEntry entry)
    {
        return (u8*)entry - GetRXBase();
    }

    bool IsJITFault(const u8* pc);
    u8* RewriteMemAccess(u8* pc);

    void SwapCodeRegion()
    {
        ptrdiff_t offset = GetCodeOffset();
        SetCodePtrUnsafe(OtherCodeRegion);
        OtherCodeRegion = offset;
    }

    melonDS::NDS& NDS;
    ptrdiff_t OtherCodeRegion;

    bool Exit;

    FetchedInstr CurInstr;
    bool Thumb;
    u32 R15;
    u32 Num;
    ARM* CurCPU;
    u32 ConstantCycles;
    u32 CodeRegion;

    BitSet32 SavedRegs;

    u32 JitMemSecondarySize;
    u32 JitMemMainSize;

    std::unordered_map<ptrdiff_t, LoadStorePatch> LoadStorePatches; 

    RegisterCache<Compiler, Arm64Gen::ARM64Reg> RegCache;

    bool CPSRDirty = false;

    bool IrregularCycles = false;

#ifdef __SWITCH__
    void* JitRWBase;
    void* JitRWStart;
    void* JitRXStart;
#endif
    void* CodeMemBase;

    void* ReadBanked, *WriteBanked;

    void* JumpToFuncs9[3];
    void* JumpToFuncs7[3];

    // [Console Type][Num][Size][Sign Extend][Output register]
    void* PatchedLoadFuncs[2][2][3][2][32];
    void* PatchedStoreFuncs[2][2][3][32];
};

}

#endif

#endif
