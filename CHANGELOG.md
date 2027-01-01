# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

# Changelog

All notable changes to dace-fortran 1.x, the line following upstream DaCe `main`.

## Unreleased

- Variables named like Python keywords (`in`, `is`, `from`, `lambda`) build. The bindings keep the Fortran names of dummies.
- **Wrong results:** a local `e`, `s` or `pi` of an inlined procedure shared its storage with a local of the same name in the
  caller. Locals named like an intrinsic (`max`, `sum`) had the same fault.
- **Wrong results:** a dummy with a lower bound other than 1 (`x(0:)`), or whose actual has one, read and wrote the wrong
  elements when its procedure was inlined, and so did its sections passed on to another procedure.
- **Wrong results:** an array of records passed to a dummy with other lower bounds (`x(0:3)`) read the members of the
  neighbouring record.
- **Wrong results:** a dummy bound to a section that starts after the lower bound of its array (`a(1:4)` of `a(0:7)`) read
  and wrote from the start of the array when the callee used it as a whole (`sum(x)`, `x = 0`).
- **Wrong results:** the bindings did not connect a dummy whose name is reserved in the SDFG (`im`, `re`, `test`, `new`):
  the kernel worked on an empty local instead, and its results were lost.
- `inline_external` binds callee dummies that have another name in the SDFG (`im`, `new`, `in`).

## 1.7.5 (2027-01-01)

- An array element passed to a rank-1 dummy that the callee uses as a whole (`var = 0`, `sum(var)`) no longer indexes past
  the first dimension of the array. The numbers were right only in column-major layout. The dummy is now a view, or the
  build stops with an error when the storage behind the element is not contiguous.
  A column whose length is provably within the first dimension, also for symbolic sizes and allocated arrays, stays a
  plain section.
- Building no longer fails with unresolved `offset_<array>_d<i>` symbols when a scalar takes its value from such a view of
  an array that the kernel allocates.
- Building no longer fails with `RecursionError` when a scalar takes its value from a view of another view, for example a
  dummy of a dummy of another shape.

## 1.7.4 (2026-12-30)

- **Wrong results:** the bindings took an `ALLOCATABLE` or `POINTER` dummy as assumed-shape, so the kernel indexed the
  caller's array from 1 wherever it starts. The wrapper now declares the dummy with its attribute. An `ALLOCATABLE`
  that the kernel would allocate and the caller passes unallocated stops the program with its name.
- **Wrong results:** `ASSOCIATED(p)` after `DEALLOCATE(p)` of a pointer of the caller answered as before the call.
- The bindings refuse a kernel that associates or nullifies a pointer of the caller or of a module: the caller's pointer
  silently kept its old target. A direct `sdfg()` call is not refused.
  A pointer component of a record gives a warning, as ICON's ocean solver keeps its arguments in one.
- An MPI buffer sized in a branch, sent twice on one request and completed only once inside the branch, was freed while
  MPI still sent it. The build now stops, as for two different requests.
- Known limit, silent: in a direct `sdfg()` call, a module pointer that one arm of an `IF` associates and the other arm
  allocates. The arm with the `ALLOCATE` writes into the array passed for the pointer.
- Known limit, silent: a procedure outside the kernel that gets a whole record is taken not to associate its pointer
  components with something else.

## 1.7.3 (2026-12-30)

- An accumulation at a vector subscript, `a(idx) = a(idx) + b`, no longer goes through a temporary array. The temporary
  (new in 1.7.2) hid the accumulation from DaCe, and the loops around it stayed sequential.

## 1.7.2 (2026-12-28)

Upgrade notes: this release fixes silent wrong results, among them ICON runs with MPI on 1.7.1. Some programs that ran
before now stop with an error:

- A direct `sdfg()` call must pass the lower bound `offset_<array>_d<i>` of each deferred-shape array of the caller.
- A `CHARACTER` dummy that the kernel tests needs its value at build time, `character_values={"flag": "c"}`.
- Constructs the frontend cannot translate correctly raise at build time or stop the program, as listed below.

- A local array sized by a variable or record member that the kernel assigns first got the size of the call, and an
  array allocated at several places with different sizes got one buffer too small for what the kernel wrote.
  Each array now has the size it has where the kernel starts to use it.
- Known limit: an `ALLOCATABLE` whose size is only known after the point where DaCe allocates it (allocated under one
  `IF`, used under the next, QE's `qgm` with ultrasoft pseudopotentials) stops the program with a message when that
  `ALLOCATE` runs. 1.7.1 wrote past the end of the buffer.
- `MATMUL` of a matrix and a vector failed to compile when both are assumed-shape dummies: their extents have different
  names, although Fortran requires them to be equal.
- The bindings gave a one-element buffer to an unallocated module array that the kernel allocates with a size of the
  call (`allocate(g(n))`), and the kernel wrote past its end. The buffer now has the size of the `ALLOCATE`.
- An array that a loop allocates in every iteration with the same size is no longer refused.
- An empty MPI slab built `MPI_Type_vector(NAN, 0, 0, ...)`, an undefined conversion. It now travels as count 0.
- A deferred-shape `ALLOCATABLE` or `POINTER` array of the caller (dummy, member, module array) has its lower bound
  from the caller: a negative literal subscript no longer becomes the bound. 1.7.1 silently read such an array shifted
  wherever the allocation starts below the lowest literal (ICON's `start_block(min_rl:)`: wrong values from two work
  ranks on). A direct `sdfg()` call passes `offset_<array>_d<i>` or raises.
- A local `ALLOCATE` sized by a variable the kernel changes later was allocated on entry with the old value: a second
  growth of ICON's request pool wrote past the end of `tmp`. The extent is now the value at the `ALLOCATE`, and the
  build raises for any other array whose size is assigned while it is allocated.
- A re-`ALLOCATE` of the caller's array (module `ALLOCATABLE` or dummy) stops the program where the caller's buffer is
  too small. 1.7.1 silently wrote past its end.
- A member of a fixed-size module array of records (`g(i)%a` with `type(t) :: g(3)`) stopped the build with a
  `KeyError`.
- An automatic or explicit-shape array whose bound is a variable the kernel changes (`real :: w(m)`, then
  `m = m - 2`) silently took the new value: `SIZE`, `LBOUND` and whole-array statements used it.
- The bindings declared an extent they had no source for as 1 when it sized an array the caller passes, and the
  wrapper handed the kernel a one-element view of it. This is now an error when the binding is built.
- An element of an integer array as an operand of an MPI call is that element. 1.7.1 silently used element 1 for a
  communicator (`comms(k)`) and for the result of `MPI_Comm_rank` / `_size`, and `MPI_Comm_split` never stored the new
  handle in `newcomm`. A root, color, key or error code gave invalid C++.
- `y = expr` into a whole array declared with a lower bound other than 1 wrote one element off.
- An MPI wait keeps the buffers of the posts it completes alive and ordered before their readers.
- An array is never allocated before the branch or loop that computes its size: the build raises. 1.7.1 silently
  allocated it with the old size when it was also used outside that branch.
- A `POINTER` or `ALLOCATABLE` member holding records, passed to a dummy and not split into one array per field, is a
  compile error when the dummy starts elsewhere than at 1, or when the struct is a local or module variable whose
  member may. It was read with the dummy's indices.
- The bindings stop when a record array of a dummy, gathered field by field, has a lower bound other than 1.
- The bindings stop when the kernel assigns a whole unallocated `ALLOCATABLE` member of a module record (`g%k = ...`)
  and the caller has not allocated it. The kernel got a one-element buffer.
- The bindings gathered and scattered a module's array of records from index 1. They use the array's own lower
  bounds, and a static one no longer fails to compile.
- The bindings stop when a `POINTER` dummy or a module array, which the kernel allocates only when it is not
  (`if (.not. allocated(x)) allocate(x(0:n))`), is already allocated from another lower bound. It was indexed from the
  bound of the `ALLOCATE`. For an `ALLOCATABLE` dummy that the kernel allocates from another bound than 1, generating
  the bindings raises. A direct call of the SDFG has no way to state a bound: element 0 of the array is the element at
  the bound of the `ALLOCATE`.
- The `bind(c)` shim takes a lower bound for each member of a time-level record (`p%v(nnow)%x`), as for other
  allocatable members, and stops on a time level below 1. It rebuilt both from index 1.
- Emitting a `bind(c)` shim raises for a scalar that sizes an array, that the kernel writes and that crosses by value: a
  dummy without `INTENT`, or a member of a record dummy without `INTENT`. The write was lost.
- A scalar member of a module record that the kernel writes and then reads as a loop bound or an index kept the value
  it had on entry, inside the kernel. Both now read the current value.
- A scalar record member that the kernel writes and that is also a bound, an index or a condition never reached the
  caller. The call now returns it (`__return_<i>`), and the bindings copy it back into the member of the record dummy
  or module record. Generating the bindings raises where they cannot assign to the member.
- Generating bindings raises when the kernel deallocates storage the caller owns (a module variable or an
  `ALLOCATABLE` or `POINTER` dummy, or a component of either) that it does not allocate again, and when it allocates
  a member in a module array of records the caller allocated (`allocate(p(i)%w(n))`) that it cannot be shown to
  deallocate before it returns. The caller was silently left as before the call. The SDFG itself builds and runs. A
  member allocated in an array `p` that the kernel also allocates still makes the build raise.
- Generating bindings also raises when the last thing the kernel does to the caller's storage on some path is a
  `DEALLOCATE`. Put a `DEALLOCATE` and its `ALLOCATE` under one `IF`: two `IF`s with the same condition are refused.
- The bindings stop when the caller has not allocated a module array and only the kernel knows its size, also when the
  kernel changes the size variable before the `ALLOCATE`. The kernel wrote past the end of a smaller buffer.
- A size or index that `MPI_Bcast`, `MPI_Recv` or another MPI call writes counts as changed. An inlined argument such as
  `a(:, k)` was taken with the new `k`.
- **Wrong results:** a section `x(1:n)` of a dummy that is itself a section or an element of an array
  (`call step(w(n+1))`) was read from the start of that array, in `SUM`, `DOT_PRODUCT`, `MATMUL` and other uses. Through
  two such calls, single elements `x(i)` were wrong too.
- **Wrong results:** `DOT_PRODUCT` and `MATMUL` of a section of a dummy with its own lower bound (`x(0:)`) that is
  bound to a section read from one element too early.
- `IF (c) p => a` for a pointer that already has a target overwrote that target with `a`. Each read of an element now
  takes the target that `p` has at that point. A write through `p`, `ASSOCIATED(p)` or a use of `p` as a whole after it is
  an error, and the bindings refuse a pointer of the caller that is rebound this way.
- A procedure called after `s%b => target` read the old target of the pointer component `s%b`, also without an `IF`. It
  reads the new one. A conditional rebind followed by a read outside that condition is an error, it overwrote the old
  target.
- A pointer that takes its target from another pointer (`p => st%rhs`, `q => p`, `p => st%rhs(:, k)`) was a copy of the
  data, and a write through it was lost. It is an alias now. The bindings refuse a pointer of the caller, or of a module,
  that the kernel associates this way: the new association would not reach the caller.
- `NULLIFY(p)` wrote zeros into the target of `p`. It leaves the data alone.
- `ASSOCIATED(p)` after `p => target` or `NULLIFY(p)` in the kernel has the answer Fortran gives. It was read from the
  caller's pointer. Where the last association is not certain, it is an error.
- An `ALLOCATE` of a pointer that the kernel also associates, or of a pointer of the caller that may have a target, is an
  error: it wrote into that target. `IF (.NOT. ASSOCIATED(p)) ALLOCATE(p(n))` is supported.
- `a(idx) = 2 * a(3)` reads `a(3)` once, before the first write.
- `fld%a = fld%a + 1` for a whole member of a single record read an operand that is not there, which could crash the
  build.
- A single-precision `COMPLEX` literal compiles, and `ALLOCATE(..., STAT=s)` builds where `s` is part of a condition.
- A kernel that allocates members in a module's array of records which the caller allocated (`allocate(p(i)%w(n))`) can
  be bound: the wrapper had no source for the size of `p`. It stops when `p` starts elsewhere than at 1, which was
  silently read from the wrong record.
- A record member with a lower bound other than 1 that is only used as a whole (`s%w = expr`) is indexed from its bound.
- A loop to `size(a(i)%w)` that also reads other arrays by its counter, or whose counter is read after it, is an error
  when the members of the records have different sizes at run time. It ran to the longest one.
- A record component with a default that the kernel never uses no longer stops the build.
- The check of a BLAS increment that has to be positive survives `simplify`.
- `ASSOCIATE` with an expression or an array element keeps the value and the element it had on entry when a `CALL`, a
  `READ` or an `ALLOCATE` in the block changes its variables. It was evaluated again at each use.
- The inliner no longer stops on `INT` of a negative constant or on a `LOGICAL(4)` or `LOGICAL(1)` constant.
- `inline_external` accepts a callee that writes a scalar record member, and returns the new value.
- `optimize()` ends with the check that no array is allocated from an old size.
- A reduction of one part of an array into another part copies only what it reads. The copy of the whole array kept the
  loop around it sequential.
- `MATMUL` and similar calls between separate parts of one array are no longer refused.
- An unused local array of size 0 in a loop no longer fails to compile (`float x[0] = {0}`).
- The error code of an MPI call (`ierr`) is set to `MPI_SUCCESS`. It was never stored, so a program that tests it read an
  undefined value. MPI aborts on an error by default.
- A program that reads the status of an `MPI_Recv`, `MPI_Wait` or `MPI_Waitall`, or gets it as a dummy argument, is
  refused: the status was never set, so the program read an undefined value.
- `MPI_BYTE` and `MPI_PACKED` are refused, their count was taken as a number of elements. `MPI_MAXLOC` and `MPI_MINLOC`
  are refused, as there is no pair datatype for them.
- An MPI buffer that is a section with a negative stride (`buf(5:2:-2, 1)`) moved the wrong elements.
- A section of an array element or column passed to a dummy of lower rank builds where it stopped with a rank error.
- An `MPI_Waitall` on a section of a request array (`reqs(3:4)`) waits for those requests, and an MPI buffer or request
  array allocated from another bound than 1 is taken from the right element.
- Known limit, silent: a `DEALLOCATE` of the caller's storage through a local pointer is not detected.
- Known limit, silent: a module pointer that one arm of an `IF` associates and the other arm allocates. The arm with the
  `ALLOCATE` writes into the array the caller passes for the pointer.
- Known limit, silent: `ASSOCIATED(p)` after a `DEALLOCATE(p)` of a pointer of the caller answers as before the call.
- Known limit, silent: a procedure outside the kernel that gets a whole record is taken not to associate its pointer
  components with something else.
- Known limit, silent: a pointer of the caller or of a module, or a pointer component of either, that the kernel
  associates (`p => a`) or nullifies keeps the caller's old association after the call, where the bindings do not refuse
  it. Data written through it does reach the target.
- Known limit, silent: an `ALLOCATABLE` dummy that the kernel allocates only when it is not allocated yet
  (`if (.not. allocated(x)) allocate(x(n))`) is read from lower bound 1, also when the caller's array starts elsewhere.
- Known limit, silent: an MPI buffer whose size is computed in a branch, with one request completed inside the branch and
  another on the same buffer completed after it, is not kept alive until the second wait.
- The offset of an `ALLOCATABLE` or `POINTER` member of a single module record was taken from the copy, so a member
  that starts elsewhere than at 1 was silently read at the wrong index.
- A member of each record of an array (`g(i)%k`) that starts elsewhere than at 1 now stops the program with an error
  that names the member.
- A static array of records inside a dummy was aliased as one contiguous section, which silently read other
  components. It is copied record by record.
- A fixed-shape member of a module record with a lower bound other than 1 (`w(0:2)`) was silently indexed from 1.

Wrong results without an error in 1.7.1, now fixed:

- A pointer in an array of records that was rebound twice copied the superseded target back over the data.
- A generated wrapper passed lower bound 1 for a record member whose caller's bound is different, and the kernel read
  outside the array.
- MPI calls on arrays with lower bounds other than 1 sent and received shifted sections, and took the partner, tag,
  count and request from the wrong elements.
- `DOT_PRODUCT` of operands of different kinds, or into a narrower kind, was not evaluated at the promoted kind.
- A variable of a type with no SDFG equivalent became a `float64`. It is now an error.
- A `CHARACTER` flag of the entry was taken to hold the first value it is compared with. State it with
  `character_values={"flag": "c"}`, a tested flag without a value is now an error.
- `ALLOCATE(p, SOURCE=s)` of a pointer allocated without copying `s`. It is now an error.
- Writes through nested members of a local record array with a runtime size were lost.
- Writes to a local record array of runtime size that cannot be split into one array per member were lost. It is now
  an error.
- A read through a local record pointer (`p => s%c(:,:,:,3)`, then `p(i,j,k)%lon`) gave 0.
- Variables in `EQUIVALENCE` became separate arrays, so a write through one never reached the other. It is now an error.
- A section passed on or used as a pointer target, taken from an array with a lower bound other than 1 (a record member
  or a section of a section included), was read and written at shifted positions.
- Arrays of records and record members with lower bounds other than 1 (`g(-2:1)`, `arr(-1:0)%x`, a nested `k(-3:5)`)
  were indexed from 1.
- A pointer bounds-remapping (`p(0:n, 1:m) => buf`) with lower bounds other than 1 was indexed from 1.
- A record array of pointers whose targets have lower bounds other than 1 was read from the wrong elements, past the
  end of the buffer.
- `optimize` could drop the value the program gives a scalar at the start of the kernel (`n = 0`, or a flag read from an
  argument), when simplification had merged it with an entry value that DaCe adds for undefined variables. A scalar
  also written elsewhere then started undefined. One without another write failed to compile (ICON `solve_nh`).
- `COUNT(expression, DIM=d)` ignored `DIM` and wrote the total into the first element.
- `COUNT(mask, DIM=d)` inside an expression (`2 * COUNT(..)`, or a `REAL` target) did the same.
- A scalar known only at run time and assigned to a whole assumed-shape or allocatable array (`w = s`) did not fill
  it. With more than one dimension the build raised.
- A scalar assigned to a whole array with a lower bound other than 1 was written at shifted positions.
- `ALLOCATE` with a computed lower bound (`a(-n:n)`), or in the arms of an `IF`, was indexed from 1. Bounds that
  differ between the `ALLOCATE`s of an array, and a bound the kernel allocates for the caller that is not 1, are now
  errors.
- A module variable written only through the dummy of an inlined or external procedure was not written back.
  Integer scalars passed to an external procedure still count as read only.
- In a `DO WHILE` or a loop with `EXIT` or `CYCLE`, an array assign ignored sections and copied the whole array.
- An elemental expression, a section or an array constructor assigned to a whole array with a lower bound other than 1
  was written at shifted positions, as was a whole flattened member.
- One value read from the target array (`a(:) = a(1) * 2`) was read again for every element.
- `a(:, 2) = a(1, :)` was copied in place and read elements it had overwritten.
- `LBOUND` of a local `ALLOCATABLE` read as 1 after `allocate(a(0:n))`.
- A `DIM` held in a variable was ignored by `CSHIFT`, `SPREAD`, `SUM`, `PRODUCT`, `MINVAL`, `MAXVAL`, `ANY` and `ALL`.
  It is now an error.
- An element written after a statement that had written the whole array (`y = w; y(2) = v(2)`), or written twice in a
  loop body, could keep the first value.
- An array read before and after a kept external call was read before the call both times.
- A pointer and its target did not see each other's writes: a read through the pointer after a write of the target,
  a read of the target after a whole-array assignment into the pointer, and an `IF` that repeats a condition after a
  write through the pointer.
- A section extent read from an array element (`a(1:ngk(1))`) was read again from the first element of an array with a
  lower bound other than 1.
- A default of an array component (`w(3) = 5.0d0`), and every default in an array of records, was lost.
- A whole use of an allocatable member of one record of an array (`sum(a(i)%w)`) read the members of all records.
- `size(a(i)%w)` of such a member returned the length of the longest one. In a dummy it is now an error, except as the
  bound of a `DO` that writes only that member at its own index.
- A guarded block that reads a `POINTER` record member of a dummy could be removed from the kernel.
- Two time levels taken from one index array (`s%p(n(1))%x` and `s%p(n(2))%x`) were bound to one argument.
- A pointer member of a record in an allocatable array, pointer-assigned twice or in both arms of an `IF`, read one of
  the targets at every access. This is now an error.
- In an array of pointer records, `q(1)%x => v(4:6)` pointed at the start of `v`. A target that is not a whole array
  with lower bounds 1 is now an error.
- MPI calls whose `count` is smaller than a buffer moved the whole buffer or section: rank 2 and higher, a `count`
  held in a variable, `MPI_Alltoall` and the gathers.
- A collective on an element actual (`MPI_Bcast(b(1, 2), n, ...)`) started at the first element of the array.
- A shorter `count` of a non-contiguous section of rank 2 or higher, which moved the whole section, is now an error.
- A `VALUE` dummy of the entry was missing from the generated wrapper and from the `bind(c)` shim, so a caller of
  either interface gave the kernel 0 for it.
- The `bind(c)` shim did not return what the kernel wrote into the members of a derived-type dummy without `INTENT`.
  A scalar dummy without `INTENT` that sizes no array is now a pointer in the shim's C signature, as an output is.
- An array function result with a lower bound other than 1 was read at shifted positions in an expression
  (`y = f(x) * 2`).
- A vector-subscript assignment read its right-hand side while overwriting it (`a(wr) = a`, `a(wr) = b + a`), and a
  source with a lower bound other than 1 (`a(wr) = b` with `b(0:2)`) was read from index 1.
- A scalar that sized an `ALLOCATE` and was reassigned kept its first value inside a later loop or `IF`.
- A dummy or `ASSOCIATE` name bound to an element, a section or a pointer target followed a later change of the
  subscript (`call bump(a(i), i)`).
- A pointer rebound under a condition and passed to a `POINTER` dummy was always rebound. This is now an error.
- A time-level index reassigned under a run-time condition or in an inner loop lost the condition. This is now an
  error.
- A module variable in the extent of a dummy that starts at an array element was read as its initial value.
- A dummy of rank 2 or more that starts at an array element (`call f(a(1, k))`) read the wrong elements. It is an
  error behind a strided section or a member of an array of records.
- A write through a view of a view did not reach the array.
- A write to an array could be left unordered against an earlier write through a view of another size.
- `optimize` could turn a loop over a call with an array element actual into a map although the calls write the same
  elements.
- The Fortran bindings dropped what the kernel wrote into a copied member (arrays of records) of a derived-type dummy
  without `INTENT`. Only `INTENT(IN)` skips the copy back.
- `ALLOCATE` of a scalar record dropped the defaults of its components. This is now an error.
- The `bind(c)` shim indexed a member of a value record from 1. A member such as `w(0:2)` is assigned as a whole.
- A second build into the same `out_dir` took a module from the source the previous build wrote there, or from an
  input it staged, and compiled the old body. The bridge writes `<name>.dace_tu.F90` and never reads it back.
- `x**2.0` was rewritten in the source to a product: `a (i)**2.0` read `a(i*i)`, `k**2.0` lost the conversion to real
  and `x**2.0**3` was computed as `x**6`. The rewrite (`rewrite_integer_powers`, `--rewrite-integer-powers`) is
  removed. The SDFG still computes whole real exponents as integer powers.
- Keeping a procedure external also emptied every procedure whose name starts with its name and `_`. Only that name and
  the specifics of a generic of that name are stubbed.
- `real(dp)` of a variable `dp`, and a kind the source defines (`wp => real32`, `rp = sp`,
  `SELECTED_REAL_KIND(6)`), were rewritten to the default width. The default table now fills in only names the source
  never declares, imports or uses as a value. `kind_map` entries still apply to any kind position.
- `real(4)` values converted to `real(8)` were combined in single precision (`dble(s) * dble(t)`).
- A `real(4)` base of a `real(8)` power (`s**2.0d0`, `dble(s)**2`) was taken in single precision by the SDFG, with and
  without the source rewrite. The base is converted to double first.
- In the single TU, an `ASSOCIATE` selector that is an expression lost its parentheses, and `v => a(2:5)`, `v(1)` read
  `a(3)`. A construct that assigns a variable its selector reads is now an error.
- The `GOTO` rewrite moved the labelled last statement of a `DO` behind the loop, joined a condition with `.or.` to
  its guard without parentheses, and let the new `DO WHILE` take an `EXIT` or `CYCLE` of the loop around it.
- `DATA` became assignments that ran on every call, ignored repeat counts and assumed lower bound 1, and `DATA` of a
  module was dropped. The statements now stay as they are.
- A type-bound call ignored `PASS(name)` and `NOPASS`. A call on a `CLASS` object went to the procedure of the
  declared type although an extension overrides it. This is now an error that names `monomorphize=`.
- `specialize_at_source` lost the parentheses around an expression argument, let a `RETURN` of the callee leave the
  caller, and moved a function call out of the loop or branch it stood in. A call it cannot inline is left as it is.
- Constant propagation ignored the type of the assigned variable (`x = 7; x / 2`), kept a module variable across a
  call that changes it and the initial value of a saved local, and evaluated `EPSILON`, `REAL` and `ANINT` unlike
  Fortran.
- Pruning removed components that only a structure constructor fills, which shifted the others.
- `consolidate_global_data` left a global that is the subscript of another global unchanged. A `DATA` or `BIND(C)`
  module variable is now an error there.
- The single TU dropped `BIND(C)` of derived types and module variables.
- `patch_mpi_sizeof` guessed 4 or 8 bytes from the name of the argument.
- A written module integer that is also a bound, an index or a condition never reached the caller, who kept the
  old value. The call now returns it (`__return_<i>`, no argument a caller has to pass), and the bindings copy it
  back into the module variable.
- `g(i)%a = x` for a module array of records `g` wrote every record.
- `z%re = v` and `z%im = v` replaced the whole complex element by `v`.
- The C shim left a record pointer it takes no argument for undefined (`p_patch%comm_pat_c`), so the binding could read
  through it and crash.
- A returned value on a path that assigns nothing is the value on entry, 0 for an `INTENT(OUT)` dummy. It stays
  unset only for a module variable that the caller of the SDFG does not pass at all.
- A module array or record member that the kernel allocates with a lower bound other than 1 no longer stops the SDFG
  build. The member of a single record also works through the bindings. Where the wrapper would have to allocate it
  itself, generating the bindings raises.
- An in-kernel `ALLOCATE` that gives a caller-owned array or module record member another lower bound than the
  caller's buffer has now aborts with both bounds, or says that the bound cannot be checked.
- An in-kernel `ALLOCATE` or `DEALLOCATE` of a member of a module record could fail the build with a `KeyError`. An
  `ALLOCATE` of such a member now keeps the caller's extents and aborts when it needs more storage than they give, as
  for a caller-owned array.
- `inline_external` connects a returned dummy of the callee to the actual argument of the call, and refuses a callee
  that returns a written module variable.
- A `VALUE` dummy named like a SymPy constant (`s`, `e`, `pi`) reached the kernel as 0.
- A written integer dummy that is also an extent, a bound or an index (`n = n - 1` with `a(n)`) never reached the
  caller. The call now returns it the same way, and the bindings copy it back into the dummy.
- The monomorphization of `ALLOCATE(arm :: a, b, stat=s)` allocated `a` only and never set `s`.
- Constant propagation kept the old value of a variable that `STAT=` or `IOSTAT=` writes.

Failed to build or raised in 1.7.1, now work:

- `SUM`, `ANY` and `ALL` of an expression with `DIM` assigned to a section.
- One value of `SUM`, `PRODUCT`, `MINVAL`, `MAXVAL`, `COUNT`, `ANY`, `ALL` or `DOT_PRODUCT` assigned to an array or
  a section.
- `COUNT(mask, DIM=d)` passed straight to another array intrinsic.
- A `ddot` increment held in a variable. An increment below 1 stops the run.
- `optimize` on ICON's full `solve_nh`: a loop of constant length zero is removed before loops become maps.
- An MPI count for a buffer whose generated count or address contains a comma (`Max(1, n)`) gave invalid C++.
- The bindings of a dummy whose record array does not include index 1 queried an element outside it.
- A reduction stored into the array it reduces (`x(1) = sum(x)`), and a library call whose operand reaches the target
  through a pointer.
- `ddot` and `sdot` of complex arrays read as reals (`ddot(2*n, cx, 1, cx, 1)`). Elements that are not consecutive are an
  error.
- Lower bounds of `allocate(a(i)%w(0:2))` in an array of records, of a local array of records `a(0:2)`, and of
  `allocate(s%p(0:3))` for records were dropped, which gave an invalid SDFG.
- `%re` and `%im` of a member of a record array.
- An MPI tag, color or key given as an array element (`tags(k)`) gave C++ that does not compile.
- `inline_external` raised when a call passed the callee's extent as another variable than the callee names it, or an
  array longer than the callee's dummy. Each call site now nests its own copy of `callee_sdfg`, which stays unchanged.
- The `bind(c)` shim of a scalar output, or of a member that is a fixed-size array of records, did not compile. A
  fixed-size array of records with allocatable members is an error.
- An element of an array member passed to an array dummy (`call f(s%v(3), 2)`).
- The multi-file pipeline (`SDFGBuilder.from_files`) runs the passes of the single-file one, so `SELECT CASE`,
  `ALLOCATE` with `SOURCE=` and reductions inside expressions work there too.
- `real(kind=8) function f` and other typed function results with `=` or nested parentheses as the entry, and
  `x * 2.0_8**2.0`.
- In the single TU: `MAX` or `MIN` of constants, a parameter defined by `KIND(1.0d0)`, a `DO WHILE` made from a
  `GOTO` inside a loop, a `GOTO` inside `SELECT CASE`, and a global array of records with `consolidate_global_data`.
- `replace_external_with_modules` put its `USE` inside a `SUBROUTINE` statement that continues over lines.
- In the single TU, `v(1)%x` of an `ASSOCIATE` name `v` of an array.

A `DIM` held in a variable, unless the array has one dimension, and a reduction into a section of a struct member that
the bridge cannot flatten, are errors.

Also errors now, naming the variable: one pointer on a local record and on another target (one of them was read at
every access), access through an associated `POINTER` member of a local record (failed in 1.7.1 with an unrelated
message), array defaults whose elements differ, defaults of a record that cannot be flattened, time levels also indexed
by an expression, and a rebound pointer member of an allocatable record array used as a whole or as a section.

## 1.7.1 (2026-12-27)

- Relative `out_dir`, output, source and include paths work in the three flang drivers, and relative
  `compile_commands.json` entries are no longer skipped.
- `preprocess_cli --inplace` keeps the file mode.
- `#if` expressions with `!=` select the right arm in the OpenACC residency scan.
- `build_sdfg_from_files` refuses inputs that share a base name instead of overwriting one.

Wrong results without an error, now fixed:

- An array member or section passed to a dummy with another lower bound (`v(0:n)` to `a(n+1)`) keeps its elements.
- A module variable keeps its initial value when a file that uses it is parsed before its module.
- A pointer read between two rebinds, or rebound in a branch, is refused instead of read through the later target.
- A copy keeps the value it read when a library call or reduction right after it writes the same array
  (`y = w` then `w = transpose(a)`).
- `dcopy` from an array section copies `n` elements from where the section starts. Before, it copied the whole array.
- `ddot` and `sdot` read `n` elements from where each operand starts, with the increments of the call.
- `norm2`, `merge`, `spread` and `cshift` of an array section read the section, and sections of an array with another
  lower bound than 1 are not shifted in `dot_product`, `matmul`, `transpose`, `count`, `minloc`, `maxloc` and `cshift`.
- An array element used as an index is read again after a called procedure changed it.
- An actual whose constant shape differs from the dummy's in more than the last dimension is refused. Shapes known only
  at run time are not compared.

Now supported, refused or failed before:

- BLAS and LAPACK operands that start at an element or a section, partial windows and increments.
- `SUM`, `PRODUCT`, `MINVAL` and `MAXVAL` with `DIM=` of an array section or into one, array constructors of array elements, `%re` and
  `%im` through a copied dummy, and assignments after a second `ALLOCATE`.
- Entry names longer than about 50 characters, records nested in the C shim, and `bind(c)` in the output of the inliner.
- `use, non_intrinsic ::`, `module x ! comment`, declarations after `#ifdef` in a stubbed procedure, and `IF (i)` resolved
  per scope.

Changed interface:

- A caller of the SDFG passes the lower bounds of a POINTER or ALLOCATABLE member that holds records
  (`offset_<name>_d<i>`), as for members of intrinsic type. The generated bindings do it.

Now a clear error:

- BLAS functions without a lowering (`dnrm2`, `dasum`, `idamax`), allocatable or pointer members below an array of derived
  type, rank-2 allocatable members of a struct array, and sources with the same stem in `emit_hlfir`.
- At run time: a module record's member that the kernel allocates and the caller left unallocated, and an array of
  records with another lower bound than 1 that goes through the generated bindings.
- `ddot` and `sdot` with an increment that is not a positive literal.

Known limits:

- A `DIM=` reduction of an expression, and a reduction or `COUNT` into a section of a struct member, can be refused with
  an error about unresolved symbols.
- Shapes of actual and dummy that are known only at run time are not compared.
- A pointer member that holds records which cannot be split into arrays is read with the lower bounds of the dummy.
- A module record's member that only an assignment allocates (`g%k = expr`) has to be allocated by the caller.

## 1.7.0 (2026-12-26)

### Breaking
- DaCe is no longer a direct dependency: install `pip install "dace-fortran[dace]<2"`. Without DaCe, importing
  `dace_fortran` is an error that names the extra.
- The extra allows DaCe 2.0.0b4 only. A later DaCe with the symbol registry needs dace-fortran 2.x.

### Fixes
- **Wrong results:** a pointer to a whole object (`p_pat => p_patch % comm_pat_e`) reads its array members with the
  target's lower bounds. Before, the generated binding passed 0 and every read was one element off (ICON's halo exchange).
- **Wrong results:** an OPTIONAL dummy of a procedure inlined several times no longer takes the name of another call's
  array. In ICON's `solve_nh`, writes to `z_dwdz_dd` went to `exner`.
- A local array whose bound is an array element (`z_dwdz_dd(nproma, kstart_dd3d(p_patch % id) : nlev, nblks)`) takes that
  element's value at entry.
- A Fortran local that no statement assigns is set to 0 at entry and is no longer an argument (ICON ocean's `n_it_sp`).
- **No made-up binding values:** a free symbol the generated binding cannot source is an error when the binding is
  built. Before, one that sizes no array was silently set to 0, also when a loop bound or a subset read it.
- A module array allocated and freed under different conditions stays an argument. Before, it became scratch storage of
  the kernel and the host lost its values.
- An integer division assigned to a symbol truncates for array elements too (`nb = (nh(1) + 3) / 4`), and one that is
  neither provably integer nor provably real is an error.
- A runtime call without a lowering is an error that names it. Before, it was dropped, `ALLOCATE(p, SOURCE=y)` of a
  pointer included.
- An FFT on a section of a remapped pointer builds.
- **Wrong results:** a pointer remap that keeps the rank (`p(1:n*m, 1:1) => a(n, m)`) uses the pointer's shape. Before, it
  was read in the target's shape.
- An unknown dtype in the C shim and a flang without its intrinsic modules are errors that name the cause.
- Remove the environment variable `HLFIR_ERROR_HELPERS`. Use `apply_external_functions(do_not_emit=[...])`.
- `specialize_scalars` raises on a loop variable or a written scalar, also under `python -O`. `specialize_scalar` is
  gone, pass one entry to `specialize_scalars`.

### Cleanup
- Remove the debug switches `DACE_HLFIR_DEBUG_FLATTEN`, `DACE_FLATTEN_DEBUG_DESIGNATE`, `HLFIR_INLINE_TRACE` and
  `HLFIR_BOUNDS_REMAP_TRACE`. `DACE_HLFIR_TRACE_PASSES` still prints each pass as it runs.
- Remove unused bridge functions and other dead code, 77 vendored CloudSC files that no test reads, and references to
  documents that do not exist.
- Drop the wording and notes about LLVM 21 and the FaCe branch, which are no longer supported or needed.

## 1.6.1 (2026-12-25)

### Fixes
- **Wrong results:** a character flag passed as a literal (`call addusxx_g(..., 'r', ...)`) now selects the arm Fortran
  selects. Before, every call silently computed the first arm the callee tests (`'c'`). QE `h_psi` on the gamma-only
  exact-exchange path passes such flags.
- A flag whose value is not known when the SDFG is built, such as a `CHARACTER` dummy of the entry, still takes the
  first arm. The build now prints a warning that names the variable and the literal it assumes.
- A character argument that an inlined procedure only passes on no longer becomes a required argument of the SDFG.
- Fix a double free of LLVM globals at interpreter exit with a monolithic `libMLIR.so`, by Faveo Hörold (#38).

## 1.6.0 (2026-12-23)

Requires `dace>=2.0.0b4`, the first DaCe release on PyPI with FaCe merged.

### Changes
- Remove `dace_fortran.dace_setup` and the `dace-fortran-setup-dace` entry point now that the required DaCe changes live on DaCe `main`.
- Bridge: kill reaching allocation sites on `DEALLOCATE`, scope branch aliases cleanly, and reset `indexStack` between `extractAST` runs (`ef24fcc4`, `a912db0f`).
- Builder: hoist branch-computed transient sizing before allocating conditionals and guard against leaking non-size symbols (`c1b779b6`, `a912db0f`).
- Bridge: delinearise element-wise sequence association past the first dimension (`cc2092d1`).

## 1.5.0 (2026-12-13)

Pins DaCe FaCe 575ca204ec, as 1.4.3.

### Changes
- remove dead binding plumbing, orphan templates and duplicate helpers (7217562b)
- Review cleanup: headers on new helpers, no leading-underscore module name (ba57eae6)
- reuse: shared helpers in builder, inliner, fortran_io, passes and tests (80ee1f24)
- bindings, fortran_io: one dtype mapper, one home for c_string, absolute imports (3ccf84c4)
- Review cleanup: tests before __main__, typed provenance, no getattr (fa43677c)
- builder: drop the unused SDFGBuilder.DTYPE alias (dfb50616)
- tests: pin the column index of the section-actual MPI buffer (954025a1)
- MPI: refuse unspliced section-alias chains and indexed section buffers (046aa634)
- bindings: rank drift check, strict dtype mapping, intrinsic extent guard (4473e0c6)
- builder: move self-free helpers out of SDFGBuilder into leaf modules (c02a4027)
- MPI: a whole-buffer use of a section-alias dummy resolves to its source slab (d901821f)
- builder: hoist redundant inline imports in emit_cfg, emit_tasklet, descriptors (91dd9dfb)
- inliner, fortran_io: absolute imports instead of parent-relative `..` (71ad5f8b)
- builder: break the descriptors <-> emit_cfg and access -> builder cycles (9a02cb3b)
- Header sweep: copyright + SPDX on every core C++/header source (8a51c772)

## 1.4.3 (2026-12-03)

Pins DaCe FaCe 575ca204ec, as 1.4.2.

### Fixes
- An in-place FFT on an array section (QE vexx's `invfft` on one wave column) reads and writes one View, so the
  transform stays in place on that section instead of writing a second container.

## 1.4.2 (2026-12-03)

Pins DaCe FaCe 575ca204ec, as 1.4.1.

### Fixes
- A Fortran integer division assigned to a symbol truncates (QE newdxx's `numblock = (ngms + 255) / 256` reached the
  interstate edge as true division).

## 1.4.1 (2026-12-01)

Pins DaCe FaCe 575ca204ec.

### Fixes
- Plain DaCe can load and reserialize SDFGs with unused frozen-signature metadata; binding signatures are available
  when dace-fortran is imported.
- `EXPONENT` uses DaCe's `frexp` wrapper.
- Generated interfaces no longer inherit scoped-name collisions from a previously built kernel.

## 1.4.0

Pins DaCe FaCe d527e94f61. Replaces the planned 1.3.1.

### Toolchain
- LLVM 22 is the core version and runs every CI lane; LLVM 23 is supported and its fast lane gates CI. LLVM 21 is no
  longer supported.

### Moved from DaCe FaCe into dace-fortran
- `dace_fortran.specialize`: `specialize_scalars`, `specialize_symbols`, `bake_symbols`, `scope_iterators` and
  `nested_bindings`, which only the Fortran frontend uses. FaCe keeps main's single `specialize_scalar`.
- `dace_fortran.config_propagation`: `ConfigPropagation`, which bakes namelist configurations into external SDFG
  variants behind a dispatcher. Its unit tests and the ICON velocity e2e test come with it.

### Fixes
- `ALLOCATE(x, SOURCE=y)` lowers to an allocation plus an assignment and keeps the source's lower bounds; the bridge
  refuses the forms the pass leaves.
- A module global the kernel allocates and frees within one call becomes a kernel-owned transient; no symbol is read
  off it.
- An inlined optional array dummy named like an entry variable stays its own variable.
- A free symbol with no source is a build error; a sourceless symbol is refused only if it sizes an array.
- Bindings: a member record that points back to its container is walked once (was a RecursionError).
- QE FFT calls transform only the array section they name.
- flang's extent clamp is peeled when a remap view's extent is rendered.
- Builder: two FaCe API differences.

### DaCe FaCe fixes picked up through the pin
- An array that each arm of a conditional sizes is allocated in every arm, and a transient is allocated after the
  branch that sizes it; the late allocation's early exit returns a list (a codegen race fix).
- Complex parts follow DaCe's fft-stockham approach (`.real`/`.imag`).

### Tests
- `vexx_bp_k_gpu` is checked against gfortran on the real and USPP exchange paths.
