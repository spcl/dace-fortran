# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
from dace_fortran.inliner.ast_desugaring import optimizations, types
from tests.inliner.fortran_test_helper import SourceCodeBuilder, parse_and_improve


def test_constant_resolving_expressions():
    """
    Tests that constant expressions, including those involving `PARAMETER`
    variables, are evaluated and folded at compile time.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
subroutine main
  implicit none
  integer, parameter :: k = 8
  integer :: a = -1, b = -1
  real, parameter :: pk = 4.1_k
  real(kind=selected_real_kind(5, 5)) :: p = 1.0_k

  if (k < 2) then
    a = k
    p = k*pk
  else if (k < 5) then
    b = k
    p = p + k*pk
  else
    a = k
    b = k
    p = a*p + k*pk
  end if
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.const_eval_nodes(ast)

    got = ast.tofortran()
    want = """
SUBROUTINE main
  IMPLICIT NONE
  INTEGER, PARAMETER :: k = 8
  INTEGER :: a = - 1, b = - 1
  REAL, PARAMETER :: pk = 4.1D0
  REAL(KIND = 4) :: p = 1.0D0
  IF (.FALSE.) THEN
    a = 8
    p = 32.79999923706055D0
  ELSE IF (.FALSE.) THEN
    b = 8
    p = p + 32.79999923706055D0
  ELSE
    a = 8
    b = 8
    p = a * p + 32.79999923706055D0
  END IF
END SUBROUTINE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_constant_expression_replacement():
    """
    Tests that constant expressions are replaced with their literal values
    throughout the code, including in exponentiation.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
module main
  implicit none
  private
  real, parameter :: &
    three = 3.0
contains
  subroutine foo
    implicit none
    real :: res1, res2, res3, unk
    real, parameter :: &
        x = -(three + 4.0), &
        y = -4.0, &
        z = 3.0
    res1 = unk ** x
    res2 = unk ** y
    res3 = unk ** z
  end subroutine foo
end module main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.const_eval_nodes(ast)

    got = ast.tofortran()
    want = """
MODULE main
  IMPLICIT NONE
  PRIVATE
  REAL, PARAMETER :: three = 3.0
  CONTAINS
  SUBROUTINE foo
    IMPLICIT NONE
    REAL :: res1, res2, res3, unk
    REAL, PARAMETER :: x = - (7.0), y = - 4.0, z = 3.0
    res1 = unk ** (- 7.0)
    res2 = unk ** (- 4.0)
    res3 = unk ** 3.0
  END SUBROUTINE foo
END MODULE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_constant_parameter_array_elements():
    """
    Tests that a rank-1 PARAMETER array element const-evaluates in the array's type,
    also where it names a kind, and that an element it cannot resolve stays in place.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
module main
  implicit none
  integer, parameter :: kinds(2) = [4, 8]
  integer, parameter :: wp = kinds(2)
  integer(kind=kinds(2)), parameter :: big = 3000000000_8
  real(kind=kinds(2)), parameter :: third = 1.0d0 / 3.0d0
  real, parameter :: arr(3) = [3, 4, 5]
  real, parameter :: weird(-1:1) = [3, 4, 5]
  integer, parameter, dimension(0:1) :: dims = (/ 6, 7 /)
  logical(4), parameter :: flags(2) = [.true., .false.]
  integer, parameter :: nested(3) = [kinds, 3]
contains
  subroutine foo(i, r1, r2, r3, r4, n1, n2, n3, b1)
    integer, intent(in) :: i
    real, intent(out) :: r1, r2, r3
    real(kind=wp), intent(out) :: r4
    integer(kind=8), intent(out) :: n1
    integer, intent(out) :: n2, n3
    logical, intent(out) :: b1
    r1 = arr(1) / 2
    r2 = weird(0)
    r3 = arr(i)
    r4 = third
    n1 = big
    n2 = dims(1)
    n3 = nested(3)
    b1 = flags(1)
  end subroutine foo
end module main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.const_eval_nodes(ast)

    got = ast.tofortran()
    want = """
MODULE main
  IMPLICIT NONE
  INTEGER, PARAMETER :: kinds(2) = [4, 8]
  INTEGER, PARAMETER :: wp = kinds(2)
  INTEGER(KIND = 8), PARAMETER :: big = 3000000000_8
  REAL(KIND = 8), PARAMETER :: third = 0.3333333333333333D0
  REAL, PARAMETER :: arr(3) = [3, 4, 5]
  REAL, PARAMETER :: weird(- 1 : 1) = [3, 4, 5]
  INTEGER, PARAMETER, DIMENSION(0 : 1) :: dims = (/6, 7/)
  LOGICAL(KIND = 4), PARAMETER :: flags(2) = [.TRUE., .FALSE.]
  INTEGER, PARAMETER :: nested(3) = [kinds, 3]
  CONTAINS
  SUBROUTINE foo(i, r1, r2, r3, r4, n1, n2, n3, b1)
    INTEGER, INTENT(IN) :: i
    REAL, INTENT(OUT) :: r1, r2, r3
    REAL(KIND = 8), INTENT(OUT) :: r4
    INTEGER(KIND = 8), INTENT(OUT) :: n1
    INTEGER, INTENT(OUT) :: n2, n3
    LOGICAL, INTENT(OUT) :: b1
    r1 = 1.5D0
    r2 = 4.0
    r3 = arr(i)
    r4 = 0.3333333333333333D0
    n1 = 3000000000_8
    n2 = 7
    n3 = nested(3)
    b1 = .TRUE.
  END SUBROUTINE foo
END MODULE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_constant_resolving_named_kind_int_literal():
    """
    An integer literal with a *named* kind (`5_i8`) must const-fold the same as
    a real literal with a named kind -- the kind Name has to be normalized to
    its string form before the kind-resolution comparisons, or evaluation
    crashes on an unhashable Name.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
subroutine main
  implicit none
  integer, parameter :: i8 = 4
  integer :: a = -1
  a = 5_i8 + 3_i8
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.const_eval_nodes(ast)

    got = ast.tofortran()
    want = """
SUBROUTINE main
  IMPLICIT NONE
  INTEGER, PARAMETER :: i8 = 4
  INTEGER :: a = - 1
  a = 8
END SUBROUTINE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_constant_resolving_non_expressions():
    """
    Tests that constants are resolved in non-expression contexts, such as
    loop bounds and function arguments.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
subroutine main
  implicit none
  integer, parameter :: k = 8
  integer :: i
  real :: a = 1
  do i = 2, k
    a = a + i * k
  end do
  a = fun(k)
  call not_fun(k, a)
  contains
  real function fun(x)
    integer, intent(in) :: x
    fun = x * k
  end function fun
  subroutine not_fun(x, y)
    integer, intent(in) :: x
    real, intent(out) :: y
    y = x * k
  end subroutine not_fun
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.const_eval_nodes(ast)

    got = ast.tofortran()
    want = """
SUBROUTINE main
  IMPLICIT NONE
  INTEGER, PARAMETER :: k = 8
  INTEGER :: i
  REAL :: a = 1
  DO i = 2, 8
    a = a + i * 8
  END DO
  a = fun(8)
  CALL not_fun(8, a)
  CONTAINS
  REAL FUNCTION fun(x)
    INTEGER, INTENT(IN) :: x
    fun = x * 8
  END FUNCTION fun
  SUBROUTINE not_fun(x, y)
    INTEGER, INTENT(IN) :: x
    REAL, INTENT(OUT) :: y
    y = x * 8
  END SUBROUTINE not_fun
END SUBROUTINE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_config_injection_type():
    """
    Tests that constant values can be injected into the AST based on derived
    type, affecting all instances of that type.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
module lib
  implicit none
  type config
    integer :: a = 8
    real :: b = 2.0
    logical :: c = .false.
  end type config
  type big_config
    type(config) :: big
  end type big_config
  type(config) :: globalo
contains
  subroutine fun(this)
    implicit none
    type(config), intent(inout) :: this
    this%b = 5.1
  end subroutine fun
end module lib

subroutine main(cfg)
  use lib
  implicit none
  type(big_config), intent(in) :: cfg
  real :: a = 1
  a = cfg%big%b + a * globalo%a
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.inject_const_evals(
        ast,
        [
            types.ConstTypeInjection(None, ("lib", "config"), ("a",), "42"),
            types.ConstTypeInjection(None, ("lib", "config"), ("b",), "10000.0"),
        ],
    )

    got = ast.tofortran()
    want = """
MODULE lib
  IMPLICIT NONE
  TYPE :: config
    INTEGER :: a = 8
    REAL :: b = 2.0
    LOGICAL :: c = .FALSE.
  END TYPE config
  TYPE :: big_config
    TYPE(config) :: big
  END TYPE big_config
  TYPE(config) :: globalo
  CONTAINS
  SUBROUTINE fun(this)
    IMPLICIT NONE
    TYPE(config), INTENT(INOUT) :: this
    this % b = 5.1
  END SUBROUTINE fun
END MODULE lib
SUBROUTINE main(cfg)
  USE lib
  IMPLICIT NONE
  TYPE(big_config), INTENT(IN) :: cfg
  REAL :: a = 1
  a = 10000.0 + a * 42
END SUBROUTINE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_config_injection_instance():
    """
    Tests that constant values can be injected into specific instances of
    variables or derived types.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
module lib
  implicit none
  type config
    integer :: a = 8
    real :: b = 2.0
    logical :: c = .false.
  end type config
  type big_config
    type(config) :: big
  end type big_config
  type(config) :: globalo
contains
  subroutine fun(this)
    implicit none
    type(config), intent(inout) :: this
    this%b = 5.1
  end subroutine fun
end module lib

subroutine main(cfg)
  use lib
  implicit none
  type(big_config), intent(in) :: cfg
  real :: a = 1
  a = cfg%big%b + a * globalo%a
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.inject_const_evals(
        ast,
        [
            types.ConstInstanceInjection(None, ("lib", "globalo"), ("a",), "42"),
            types.ConstInstanceInjection(None, ("main", "cfg"), ("big", "b"), "10000.0"),
        ],
    )

    got = ast.tofortran()
    want = """
MODULE lib
  IMPLICIT NONE
  TYPE :: config
    INTEGER :: a = 8
    REAL :: b = 2.0
    LOGICAL :: c = .FALSE.
  END TYPE config
  TYPE :: big_config
    TYPE(config) :: big
  END TYPE big_config
  TYPE(config) :: globalo
  CONTAINS
  SUBROUTINE fun(this)
    IMPLICIT NONE
    TYPE(config), INTENT(INOUT) :: this
    this % b = 5.1
  END SUBROUTINE fun
END MODULE lib
SUBROUTINE main(cfg)
  USE lib
  IMPLICIT NONE
  TYPE(big_config), INTENT(IN) :: cfg
  REAL :: a = 1
  a = 10000.0 + a * 42
END SUBROUTINE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_config_injection_array():
    """
    Tests that constant values can be injected for array properties, such as
    the allocation status of an allocatable array.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
module lib
  implicit none
  type config
    integer, allocatable :: a(:, :)
  end type config
contains
  real function fun(this)
    implicit none
    type(config), intent(inout) :: this
    if (allocated(this%a)) then  ! This will be replaced even though it is an out (i.e., beware of invalid injections).
      fun = 5.1
    else
      fun = -1
    endif
  end function fun
end module lib

subroutine main(cfg)
  use lib
  implicit none
  type(config), intent(in) :: cfg
  real :: a = 1
  if (allocated(cfg%a)) a = 7.2
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.inject_const_evals(
        ast,
        [
            types.ConstTypeInjection(None, ("lib", "config"), ("a_a",), "true"),
        ],
    )

    got = ast.tofortran()
    want = """
MODULE lib
  IMPLICIT NONE
  TYPE :: config
    INTEGER, ALLOCATABLE :: a(:, :)
  END TYPE config
  CONTAINS
  REAL FUNCTION fun(this)
    IMPLICIT NONE
    TYPE(config), INTENT(INOUT) :: this
    IF (.TRUE.) THEN
      fun = 5.1
    ELSE
      fun = - 1
    END IF
  END FUNCTION fun
END MODULE lib
SUBROUTINE main(cfg)
  USE lib
  IMPLICIT NONE
  TYPE(config), INTENT(IN) :: cfg
  REAL :: a = 1
  IF (.TRUE.) a = 7.2
END SUBROUTINE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_config_injection_allocatable_fixing():
    """
    Tests that an allocatable array can be converted to a static array by
    injecting its dimensions.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
module lib
  implicit none
  type config
    integer, allocatable :: a(:, :)
  end type config
end module lib

subroutine main(cfg, b, c, d)
  use lib
  implicit none
  type(config), intent(in) :: cfg
  real, allocatable, intent(inout) :: b(:)
  real, allocatable, intent(inout) :: c(:, :)
  real, allocatable, intent(inout) :: d(:)
  real :: a = 1
  if (allocated(cfg%a)) a = 7.2
  if (allocated(b)) b = 7.2
  if (allocated(c)) c = 7.2
  if (allocated(d)) d = 7.2
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.inject_const_evals(
        ast,
        [
            types.ConstTypeInjection(None, ("lib", "config"), ("a_a",), "true"),
            types.ConstTypeInjection(None, ("lib", "config"), ("__f2dace_SA_a_d_0_s",), "3"),
            types.ConstTypeInjection(None, ("lib", "config"), ("__f2dace_SOA_a_d_0_s",), "1"),
            types.ConstTypeInjection(None, ("lib", "config"), ("__f2dace_SA_a_d_1_s",), "3"),
            types.ConstTypeInjection(None, ("lib", "config"), ("__f2dace_SOA_a_d_1_s",), "2"),
            types.ConstInstanceInjection(None, ("main", "b_a"), tuple(), "true"),
            types.ConstInstanceInjection(None, ("main", "__f2dace_SA_b_d_0_s"), tuple(), "4"),
            types.ConstInstanceInjection(None, ("main", "__f2dace_SOA_b_d_0_s"), tuple(), "1"),
            types.ConstInstanceInjection(None, ("main", "c_a"), tuple(), "true"),
            types.ConstInstanceInjection(None, ("main", "__f2dace_SA_c_d_0_s"), tuple(), "4"),
            types.ConstInstanceInjection(None, ("main", "__f2dace_SOA_c_d_0_s"), tuple(), "1"),
            types.ConstInstanceInjection(None, ("main", "d_a"), tuple(), "false"),
            types.ConstInstanceInjection(None, ("main", "__f2dace_SA_d_d_0_s"), tuple(), "4"),
            types.ConstInstanceInjection(None, ("main", "__f2dace_SOA_d_d_0_s"), tuple(), "1"),
        ],
    )

    got = ast.tofortran()
    want = """
MODULE lib
  IMPLICIT NONE
  TYPE :: config
    INTEGER(KIND = 4) :: a(1 : 3, 2 : 4)
  END TYPE config
END MODULE lib
SUBROUTINE main(cfg, b, c, d)
  USE lib
  IMPLICIT NONE
  TYPE(config), INTENT(IN) :: cfg
  REAL(KIND = 4), INTENT(INOUT) :: b(1 : 4)
  REAL, ALLOCATABLE, INTENT(INOUT) :: c(:, :)
  REAL(KIND = 4), INTENT(INOUT) :: d(1 : 4)
  REAL :: a = 1
  IF (.TRUE.) a = 7.2
  IF (.TRUE.) b = 7.2
  IF (.TRUE.) c = 7.2
  IF (.FALSE.) d = 7.2
END SUBROUTINE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_practically_constant_arguments():
    """
    Tests that arguments to functions that are always called with the same
    constant value are replaced by that value within the function body.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
module lib
  implicit none
contains
  real function fun(cond, kwcond, opt)
    implicit none
    logical, intent(in) :: cond, kwcond
    logical, optional, intent(in) :: opt
    logical :: real_opt = .false.
    if (present(opt)) then
      real_opt = opt
    end if
    if (cond .and. kwcond .and. real_opt) then
      fun = -2.7
    else
      fun = 4.2
    end if
  end function fun

  real function not_fun(cond, kwcond, opt)
    implicit none
    logical, intent(in) :: cond, kwcond
    logical, optional, intent(in) :: opt
    logical :: real_opt = .false.
    if (present(opt)) then
      real_opt = opt
    end if
    if (cond .and. kwcond .and. real_opt) then
      not_fun = -500.1
    else
      not_fun = 9600.8
    end if
  end function not_fun

  subroutine user_1()
    implicit none
    real :: c
    c = fun(.false., kwcond=.false., opt=.true.)*not_fun(.false., kwcond=.false., opt=.false.)
  end subroutine user_1

  subroutine user_2()
    implicit none
    real :: c
    c = 3*fun(.false., kwcond=.false., opt=.true.)*not_fun(.true., kwcond=.true., opt=.true.)
  end subroutine user_2
end module lib

subroutine main()
  use lib
  implicit none
  call user_1()
  call user_2()
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.make_practically_constant_arguments_constants(ast, [("main",)])

    got = ast.tofortran()
    want = """
MODULE lib
  IMPLICIT NONE
  CONTAINS
  REAL FUNCTION fun(cond, kwcond, opt)
    IMPLICIT NONE
    LOGICAL, INTENT(IN) :: cond, kwcond
    LOGICAL, OPTIONAL, INTENT(IN) :: opt
    LOGICAL :: real_opt = .FALSE.
    IF (.TRUE.) THEN
      real_opt = .TRUE.
    END IF
    IF (.FALSE. .AND. .FALSE. .AND. real_opt) THEN
      fun = - 2.7
    ELSE
      fun = 4.2
    END IF
  END FUNCTION fun
  REAL FUNCTION not_fun(cond, kwcond, opt)
    IMPLICIT NONE
    LOGICAL, INTENT(IN) :: cond, kwcond
    LOGICAL, OPTIONAL, INTENT(IN) :: opt
    LOGICAL :: real_opt = .FALSE.
    IF (.TRUE.) THEN
      real_opt = opt
    END IF
    IF (cond .AND. kwcond .AND. real_opt) THEN
      not_fun = - 500.1
    ELSE
      not_fun = 9600.8
    END IF
  END FUNCTION not_fun
  SUBROUTINE user_1
    IMPLICIT NONE
    REAL :: c
    c = fun(.FALSE., kwcond = .FALSE., opt = .TRUE.) * not_fun(.FALSE., kwcond = .FALSE., opt = .FALSE.)
  END SUBROUTINE user_1
  SUBROUTINE user_2
    IMPLICIT NONE
    REAL :: c
    c = 3 * fun(.FALSE., kwcond = .FALSE., opt = .TRUE.) * not_fun(.TRUE., kwcond = .TRUE., opt = .TRUE.)
  END SUBROUTINE user_2
END MODULE lib
SUBROUTINE main
  USE lib
  IMPLICIT NONE
  CALL user_1
  CALL user_2
END SUBROUTINE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_exploit_locally_constant_variables():
    """
    Tests that locally constant variables are propagated and folded into
    expressions within their scope.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
subroutine main()
  implicit none
  logical :: cond
  real :: out
  integer :: i
  logical :: arr(5)
  cond = .true.
  out = 0.
  arr = .true.

  ! `cond` is known in this block and doesn't change. `out` is unknown`, since it changes conditionally.
  if (cond) out = out + 1.
  out = out*2
  if (cond) then
    out = out + 1.
  else
    out = out - 1.
  end if

  ! `cond` is unknown after this, since it changes conditionally.
  if (out .gt. 20) cond = .false.
  if (cond) out = out + 100.

  ! `cond` is known again, and even `out` this time.
  cond = .true.
  out = 7.2
  out = out*2.0
  out = fun(.not. cond, out)

  ! A simple do loop with `i` as loop variable.
  do i=1, 20
    out = out + 1.
  end do
  ! TODO: `i` should be known at this point, since do loop is deterministic.
  i = i + 1

  ! A locally constant set in the body of a loop carries to the later statements
  ! of the same body (but not past the loop).
  do i=1, 5
    out = 14.4
    if (cond) then
      out = out * i
    end if
  end do

  ! A simple do-while loop with `i` as loop variable, `i` becomes unknown.
  i = 0
  do while (i < 10)
    out = out + 1
    i = i + 1
  end do

  ! Just making sure that `cond` is still known after all the loops.
  if (cond) out = out + 1.

  ! `cond` evaluation inside a branch should also happen.
  if (cond) then
    cond = .true.
    if (cond) then
      out = out + 1.
    else
      out = out + 7.
    end if
  end if

  ! The content of an array we don't track.
  arr = .false.
  do i=1, 5
    if (arrfun(arr) .or. arr(2)) then
      out = out + 3.14
    end if
  end do

contains
  real function fun(cond, out)
    implicit none
    logical, intent(in) :: cond
    real, intent(inout) :: out
    if (cond) out = out + 42
    fun = out + 1.0
  end function fun
  logical function arrfun(arr)
    implicit none
    logical, intent(in) :: arr(:)
    arrfun = arr(1)
  end function arrfun
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.exploit_locally_constant_variables(ast)

    got = ast.tofortran()
    want = """
SUBROUTINE main
  IMPLICIT NONE
  LOGICAL :: cond
  REAL :: out
  INTEGER :: i
  LOGICAL :: arr(5)
  cond = .TRUE.
  out = 0.
  arr = .TRUE.
  IF (.TRUE.) out = 0.0 + 1.
  out = out * 2
  IF (.TRUE.) THEN
    out = out + 1.
  ELSE
    out = out - 1.
  END IF
  IF (out .GT. 20) cond = .FALSE.
  IF (cond) out = out + 100.
  cond = .TRUE.
  out = 7.2
  out = 7.2 * 2.0
  out = fun(.NOT. .TRUE., out)
  DO i = 1, 20
    out = out + 1.
  END DO
  i = i + 1
  DO i = 1, 5
    out = 14.4
    IF (.TRUE.) THEN
      out = 14.4 * i
    END IF
  END DO
  i = 0
  DO WHILE (i < 10)
    out = out + 1
    i = i + 1
  END DO
  IF (.TRUE.) out = out + 1.
  IF (.TRUE.) THEN
    cond = .TRUE.
    IF (.TRUE.) THEN
      out = out + 1.
    ELSE
      out = out + 7.
    END IF
  END IF
  arr = .FALSE.
  DO i = 1, 5
    IF (arrfun(arr) .OR. arr(2)) THEN
      out = out + 3.14
    END IF
  END DO
  CONTAINS
  REAL FUNCTION fun(cond, out)
    IMPLICIT NONE
    LOGICAL, INTENT(IN) :: cond
    REAL, INTENT(INOUT) :: out
    IF (cond) out = out + 42
    fun = out + 1.0
  END FUNCTION fun
  LOGICAL FUNCTION arrfun(arr)
    IMPLICIT NONE
    LOGICAL, INTENT(IN) :: arr(:)
    arrfun = arr(1)
  END FUNCTION arrfun
END SUBROUTINE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_exploit_locally_constant_struct_members():
    """
    Tests that locally constant struct members are exploited.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
subroutine main()
  implicit none
  type config
    logical :: cond = .true.
  end type config
  type(config) :: cond
  real :: out
  out = 0.

  cond % cond = .true.
  if (cond % cond) out = out + 1.
  out = out*2
  if (cond % cond) then
    out = out + 1.
  else
    out = out - 1.
  end if

  if (out .gt. 20) cond % cond = .false.
  if (cond % cond) out = out + 100.

  cond % cond = .true.
  out = 7.2
  out = out*2.0
  out = fun(.not. cond % cond, out)

  if (cond % cond) out = out + 1.

contains
  real function fun(cond, out)
    implicit none
    logical, intent(in) :: cond
    real, intent(inout) :: out
    if (cond) out = out + 42
    fun = out + 1.0
  end function fun
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.exploit_locally_constant_variables(ast)

    got = ast.tofortran()
    want = """
SUBROUTINE main
  IMPLICIT NONE
  TYPE :: config
    LOGICAL :: cond = .TRUE.
  END TYPE config
  TYPE(config) :: cond
  REAL :: out
  out = 0.
  cond % cond = .TRUE.
  IF (.TRUE.) out = 0.0 + 1.
  out = out * 2
  IF (.TRUE.) THEN
    out = out + 1.
  ELSE
    out = out - 1.
  END IF
  IF (out .GT. 20) cond % cond = .FALSE.
  IF (cond % cond) out = out + 100.
  cond % cond = .TRUE.
  out = 7.2
  out = 7.2 * 2.0
  out = fun(.NOT. .TRUE., out)
  IF (.TRUE.) out = out + 1.
  CONTAINS
  REAL FUNCTION fun(cond, out)
    IMPLICIT NONE
    LOGICAL, INTENT(IN) :: cond
    REAL, INTENT(INOUT) :: out
    IF (cond) out = out + 42
    fun = out + 1.0
  END FUNCTION fun
END SUBROUTINE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_exploit_locally_constant_pointers():
    """
    Tests that locally constant pointers are exploited.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
subroutine main()
  implicit none
  type cfg
    real, pointer :: ptr => null()
  end type cfg
  type(cfg) :: c
  real, target :: data = 0.
  real, pointer :: ptr => null()
  integer, target :: i
  integer, pointer :: iptr => null()
  integer :: iarr(4) = 0

  ptr => data
  c % ptr => ptr
  iptr => i
  data = 2.
  ptr = data + 1.
  c % ptr = c % ptr + 7.
  if (c % ptr > 0.) c % ptr = 0.
  iptr = 4
  do i = 2, 4
    if (c % ptr > 0.) then
      c % ptr = c % ptr + 1.5
      iarr(iptr) = iarr(iptr-1) + 1
    end if
  end do
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.exploit_locally_constant_variables(ast)

    got = ast.tofortran()
    want = """
SUBROUTINE main
  IMPLICIT NONE
  TYPE :: cfg
    REAL, POINTER :: ptr => NULL()
  END TYPE cfg
  TYPE(cfg) :: c
  REAL, TARGET :: data = 0.
  REAL, POINTER :: ptr => NULL()
  INTEGER, TARGET :: i
  INTEGER, POINTER :: iptr => NULL()
  INTEGER :: iarr(4) = 0
  ptr => data
  c % ptr => data
  iptr => i
  data = 2.
  data = 2.0 + 1.
  data = data + 7.
  IF (data > 0.) data = 0.
  i = 4
  DO i = 2, 4
    IF (data > 0.) THEN
      data = data + 1.5
      iarr(i) = iarr(i - 1) + 1
    END IF
  END DO
END SUBROUTINE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_local_pointer_not_substituted_as_call_argument():
    """
    A locally-constant pointer must NOT have its target substituted in when it
    is passed as an actual argument: the callee's dummy may be a POINTER, and a
    pointer's target expression is not itself a pointer (invalid Fortran). Its
    uses in plain expressions are still folded.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
subroutine main()
  implicit none
  real, target :: data = 0.
  real, pointer :: ptr => null()

  ptr => data
  call use_ptr(ptr)
contains
  subroutine use_ptr(q)
    real, pointer :: q
    q = 1.0
  end subroutine use_ptr
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.exploit_locally_constant_variables(ast)

    got = ast.tofortran()
    # The pointer association is kept and the call still passes the POINTER
    # variable -- NOT its target `data` (which would not compile: `data` is a
    # TARGET, not a POINTER).
    assert "ptr => data" in got
    assert "CALL use_ptr(ptr)" in got
    assert "use_ptr(data)" not in got
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_replace_case_selector_consts():
    """
    Tests that constants in CASE selectors are replaced.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
module lib
  implicit none
  integer, parameter :: a = 1

contains
  subroutine foo(b)
    integer, intent(inout) :: b

    select case(b)
    case(a)
      b = 5
    end select
  end subroutine foo
end module lib

subroutine main()
  use lib
  implicit none
  integer :: b
  call foo(b)
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.const_eval_nodes(ast)

    got = ast.tofortran()
    want = """
MODULE lib
  IMPLICIT NONE
  INTEGER, PARAMETER :: a = 1
  CONTAINS
  SUBROUTINE foo(b)
    INTEGER, INTENT(INOUT) :: b
    SELECT CASE (b)
    CASE (1)
      b = 5
    END SELECT
  END SUBROUTINE foo
END MODULE lib
SUBROUTINE main
  USE lib
  IMPLICIT NONE
  INTEGER :: b
  CALL foo(b)
END SUBROUTINE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_constant_function_evaluation():
    """
    Tests that intrinsic functions with constant arguments are evaluated at
    compile time.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
subroutine main
  implicit none
  double precision :: a = sqrt(4.)
  double precision :: b = cos(0.)
  double precision :: c = abs(-3.)
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.const_eval_nodes(ast)

    got = ast.tofortran()
    want = """
SUBROUTINE main
  IMPLICIT NONE
  DOUBLE PRECISION :: a = 2.0
  DOUBLE PRECISION :: b = 1.0
  DOUBLE PRECISION :: c = 3.0
END SUBROUTINE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_exploit_locally_constant_selected_real_kind():
    """``SELECTED_REAL_KIND`` folds to flang's kind; P and R are optional, and may come by keyword in any order."""
    want = {
        "selected_real_kind(6, 37)": "4",
        "selected_real_kind(12, 307)": "8",
        "selected_real_kind(7, 5)": "8",
        "selected_real_kind(3, 5)": "4",
        "selected_real_kind(1, 5)": "3",
        "selected_real_kind(3)": "2",
        "selected_real_kind(4)": "4",
        "selected_real_kind(6)": "4",
        "selected_real_kind(7)": "8",
        "selected_real_kind(8)": "8",
        "selected_real_kind(12)": "8",
        "selected_real_kind(pq)": "8",
        "selected_real_kind(r=4)": "2",
        "selected_real_kind(r=5)": "3",
        "selected_real_kind(r=37)": "3",
        "selected_real_kind(r=38)": "8",
        "selected_real_kind(r=126)": "8",
        "selected_real_kind(p=12, r=1)": "8",
        "selected_real_kind(R=37, P=1)": "3",
        "selected_real_kind(6, r=37)": "4",
        # A non-constant argument or a RADIX stays for flang to resolve.
        "selected_real_kind(n)": "k",
        "selected_real_kind(r=n)": "k",
        "selected_real_kind(1, n)": "k",
        "selected_real_kind(radix=3, p=3)": "k",
    }
    body = "\n".join(f"  k = {call}\n  dummy = k" for call in want)
    sources, _ = (
        SourceCodeBuilder()
        .add_file(f"""
subroutine main(n)
  implicit none
  integer, intent(in) :: n
  integer, parameter :: pq = 7
  integer :: k, dummy
{body}
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    got = optimizations.exploit_locally_constant_variables(parse_and_improve(sources)).tofortran()
    assert [line.strip() for line in got.splitlines() if "dummy =" in line] == [f"dummy = {v}" for v in want.values()]


def test_exploit_locally_constant_not_kept_after_do():
    """
    Tests that a do block's writes are unknown after it, since it may run zero times.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
subroutine main(n, r, s)
  implicit none
  integer, intent(in) :: n
  real, intent(out) :: r, s
  real :: x
  integer :: i, j

  x = 1.
  do i=1, n
    x = 14.4
  end do
  r = x

  x = 1.
  s = 0.
  do i=1, n
    do j=1, n - 1
      x = 2.
    end do
    s = s + x
  end do
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.exploit_locally_constant_variables(ast)

    got = ast.tofortran()
    want = """
SUBROUTINE main(n, r, s)
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: n
  REAL, INTENT(OUT) :: r, s
  REAL :: x
  INTEGER :: i, j
  x = 1.
  DO i = 1, n
    x = 14.4
  END DO
  r = x
  x = 1.
  s = 0.
  DO i = 1, n
    DO j = 1, n - 1
      x = 2.
    END DO
    s = s + x
  END DO
END SUBROUTINE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def folded_result(body: str, optimize=optimizations.exploit_locally_constant_variables) -> str:
    sources, _ = SourceCodeBuilder().add_file(body).check_with_gfortran().get()
    got = optimize(parse_and_improve(sources)).tofortran()
    (line,) = [line.strip() for line in got.split("\n") if line.strip().startswith("x =")]
    return line


def test_exploit_locally_constant_pointer_keeps_its_variable_subscript():
    """``ptr`` stays bound to the element chosen at ``=>``, whatever ``i`` becomes."""
    line = folded_result("""
subroutine main(n, x)
  implicit none
  integer, intent(in) :: n
  real, intent(out) :: x
  real, target :: arr(4)
  real, pointer :: ptr
  integer :: i
  arr = 1.0
  i = n
  ptr => arr(i)
  i = i + 1
  x = ptr
end subroutine main
""")
    assert line == "x = ptr"


def test_exploit_locally_constant_pointer_folds_while_its_subscript_is_unwritten():
    """Nothing writes ``i`` after ``=>``, so ``ptr`` still names ``arr(i)``."""
    line = folded_result("""
subroutine main(n, x)
  implicit none
  integer, intent(in) :: n
  real, intent(out) :: x
  real, target :: arr(4)
  real, pointer :: ptr
  integer :: i
  arr = 1.0
  i = n
  ptr => arr(i)
  x = ptr
end subroutine main
""")
    assert line == "x = arr(i)"


def test_exploit_locally_constant_not_kept_across_a_call():
    """The callee may write a bare actual argument."""
    line = folded_result("""
subroutine main(x)
  implicit none
  real, intent(out) :: x
  real :: v
  v = 1.
  call f(v)
  x = v
contains
  subroutine f(b)
    real, intent(inout) :: b
    b = 7.
  end subroutine f
end subroutine main
""")
    assert line == "x = v"


def test_exploit_locally_constant_component_not_kept_after_whole_struct_write():
    """Assigning the whole struct replaces every component."""
    line = folded_result("""
subroutine main(u, x)
  implicit none
  type t
    real :: a
  end type t
  type(t), intent(in) :: u
  real, intent(out) :: x
  type(t) :: s
  s % a = 1.
  s = u
  x = s % a
end subroutine main
""")
    assert line == "x = s % a"


def test_exploit_locally_constant_not_kept_across_a_call_with_a_subscripted_actual():
    """A subscripted actual hands the callee that element, so only that element's
    constant dies -- dropping the whole root would be both unsound (the root key
    does not cover the element key) and needlessly pessimistic."""
    line = folded_result("""
subroutine main(x)
  implicit none
  real, intent(out) :: x
  real :: v(2)
  v(1) = 1.
  v(2) = 2.
  call f(v(1))
  x = v(1)
end subroutine main
""")
    assert line == "x = v(1)"


def test_exploit_locally_constant_sectioned_actual_invalidates_the_elements_beneath_it():
    """A sectioned actual (``call f(v(2, :))``) hands the callee a view of a whole
    dimension, so the callee may write any element of it.

    The write key must therefore carry a wildcard for every dimension the actual
    leaves open; keying it by the subscripts literally written would leave the
    constant folded for ``v(2, 3)`` alive across the call."""
    line = folded_result("""
subroutine main(x)
  implicit none
  integer, intent(out) :: x
  integer :: v(2, 3)
  v(2, 3) = 5
  call f(v(2, :))
  x = v(2, 3)
end subroutine main
""")
    assert line == "x = v(2, 3)"


def test_exploit_locally_constant_pointer_target_substituted_in_a_sectioned_actual():
    """An element or section of a locally-constant pointer keeps being resolved to
    its target when passed as an actual.

    Suppressing *value* folding for writable actuals must not suppress *pointer*
    resolution: ``vp(:, :, k)`` is an actual of the pointer ``vp``, and its target
    ``w(:, :, k)`` is what the committed ICON-O TU carries. Only a bare Name
    actual (whose dummy may itself be a POINTER) is left untouched."""
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
module m
  implicit none
  real, target :: w(3, 3, 2) = 0.
contains
  subroutine main(x)
    real, intent(out) :: x
    real, pointer :: vp(:, :, :)
    integer :: k = 1
    vp => w
    call sink(vp(:, 2, k))
  end subroutine main
  subroutine sink(a)
    real, intent(in) :: a(:)
    print *, a(1)
  end subroutine sink
end module m
""")
        .check_with_gfortran()
        .get()
    )
    got = optimizations.exploit_locally_constant_variables(parse_and_improve(sources)).tofortran()
    assert "CALL sink(w(:, 2, k))" in got
    assert "CALL sink(vp" not in got
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_exploit_locally_constant_sibling_element_survives_a_subscripted_actual():
    """The call writes ``v(1)`` only; ``v(2)`` is untouched and may still fold."""
    line = folded_result("""
subroutine main(x)
  implicit none
  real, intent(out) :: x
  real :: v(2)
  v(1) = 1.
  v(2) = 2.
  call f(v(1))
  x = v(2)
end subroutine main
""")
    assert line == "x = 2.0"


def test_exploit_locally_constant_broadcast_does_not_alias_a_multidim_element():
    """Keying an element by one step per dimension must match the broadcast's
    key: ``quux % marrs % scalar = 7`` overwrites all nine elements of the 2-D
    array, so the constant folded for ``marrs(2, 3)`` must go."""
    line = folded_result("""
subroutine main(x)
  implicit none
  integer, intent(out) :: x
  type bar
    integer :: scalar
  end type bar
  type foo
    type(bar) :: marrs(3, 3)
  end type foo
  type(foo) :: quux
  quux % marrs(2, 3) % scalar = 5
  quux % marrs % scalar = 7
  x = quux % marrs(2, 3) % scalar
end subroutine main
""")
    assert line == "x = quux % marrs(2, 3) % scalar"


def test_exploit_locally_constant_row_section_does_not_alias_a_multidim_element():
    """A sectioned broadcast (``marrs(2, :)``) reaches ``marrs(2, 3)`` too."""
    line = folded_result("""
subroutine main(x)
  implicit none
  integer, intent(out) :: x
  type bar
    integer :: scalar
  end type bar
  type foo
    type(bar) :: marrs(3, 3)
  end type foo
  type(foo) :: quux
  quux % marrs(2, 3) % scalar = 5
  quux % marrs(2, :) % scalar = 7
  x = quux % marrs(2, 3) % scalar
end subroutine main
""")
    assert line == "x = quux % marrs(2, 3) % scalar"


def test_real4_parameter_element_keeps_its_value_when_widened():
    """A real(8) array built from single-precision literals holds their exact value, not their shortest decimal."""
    line = folded_result(
        """
subroutine main(x)
  implicit none
  real(8), parameter :: t(2) = [0.1, 0.2]
  real(8), intent(out) :: x
  x = t(1)
end subroutine main
""",
        optimizations.const_eval_nodes,
    )
    assert line == "x = 0.10000000149011612D0"


def test_real_value_in_an_integer_parameter_array_stays_a_read():
    """The array's kind cannot hold the value, so the element is not folded."""
    line = folded_result(
        """
subroutine main(x)
  implicit none
  integer, parameter :: t(2) = [1.5, 2.5]
  integer, intent(out) :: x
  x = t(1)
end subroutine main
""",
        optimizations.const_eval_nodes,
    )
    assert line == "x = t(1)"


# Reproducer: sound PRESENT folding for forwarded optionals; per-copy pointer-view lowering (930c46f)
def test_forwarded_caller_optional_presence_not_folded():
    """A dummy whose actual is a bare reference to the CALLER's own OPTIONAL
    dummy keeps its ``PRESENT`` guard: absence propagates through such an
    actual (F2018 15.5.2.12), so presence is a runtime property of the caller.

    ICON's ``div_oce_3D_mlevels`` forwards its optional ``opt_start_level``
    positionally into ``div_oce_3D_mlevels_onTriangles``.  Folding
    ``PRESENT(opt_start_level)`` to ``.TRUE.`` deleted the callee's
    ``ELSE start_level = 1`` default, so the (actually absent) scalar read 0
    and the vertical loop ran from level 0 -- an out-of-bounds read with
    silently wrong ocean numerics in the extracted single TU.
    """
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
module lib
  implicit none
contains
  subroutine inner(field, nlev, opt_start_level)
    implicit none
    real, intent(inout) :: field(:)
    integer, intent(in) :: nlev
    integer, optional, intent(in) :: opt_start_level
    integer :: start_level, k
    if (present(opt_start_level)) then
      start_level = opt_start_level
    else
      start_level = 1
    end if
    do k = start_level, nlev
      field(k) = field(k) + 1.0
    end do
  end subroutine inner

  subroutine outer(field, nlev, opt_start_level)
    implicit none
    real, intent(inout) :: field(:)
    integer, intent(in) :: nlev
    integer, optional, intent(in) :: opt_start_level
    call inner(field, nlev, opt_start_level)
  end subroutine outer
end module lib

subroutine main(field, nlev)
  use lib
  implicit none
  real, intent(inout) :: field(:)
  integer, intent(in) :: nlev
  call outer(field, nlev)
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.make_practically_constant_arguments_constants(ast, [("main",)])

    got = ast.tofortran()
    # inner's guard survives verbatim: runtime PRESENT test + the ELSE default.
    assert "PRESENT(opt_start_level)" in got, got
    assert "start_level = 1" in got, got
    assert ".TRUE." not in got, got


if __name__ == "__main__":
    test_constant_resolving_expressions()
    test_constant_expression_replacement()
    test_constant_parameter_array_elements()
    test_constant_resolving_non_expressions()
    test_config_injection_type()
    test_config_injection_instance()
    test_config_injection_array()
    test_config_injection_allocatable_fixing()
    test_practically_constant_arguments()
    test_exploit_locally_constant_variables()
    test_exploit_locally_constant_struct_members()
    test_exploit_locally_constant_pointers()
    test_exploit_locally_constant_selected_real_kind()
    test_replace_case_selector_consts()
    test_constant_function_evaluation()


def test_const_eval_keyword_value_matching_keyword_name():
    """A ``kw=value`` actual argument whose VALUE name equals the keyword name
    (e.g. ``use_g2g=use_g2g``, where the value is a module PARAMETER and the
    keyword is the callee's dummy of the same name) must still resolve + fold the
    value to the parameter's constant.

    Regression: the keyword-skip in ``search_scope_spec`` / ``search_local_alias_spec``
    compared NAMES (``kw.string == node.string``) instead of node IDENTITY, so the
    value reference was wrongly treated as "a keyword" and left unresolved -- which
    later let pruning drop the parameter and leave a dangling reference (the ICON
    halo ``p_irecv(..., use_g2g=use_g2g)`` non-OpenACC build)."""
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
module m
  implicit none
  logical, parameter :: use_g2g = .false.
contains
  subroutine main(x)
    real, intent(inout) :: x
    call recv(x, use_g2g=use_g2g)
  end subroutine main
  subroutine recv(x, use_g2g)
    real, intent(inout) :: x
    logical, intent(in) :: use_g2g
  end subroutine recv
end module m
""")
        .check_with_gfortran()
        .get()
    )
    ast = parse_and_improve(sources)
    ast = optimizations.const_eval_nodes(ast)
    got = ast.tofortran()
    # the value reference folded to the parameter's constant (not left symbolic)
    assert "use_g2g = .FALSE." in got, got
    test_forwarded_caller_optional_presence_not_folded()
    test_exploit_locally_constant_not_kept_after_do()
    test_exploit_locally_constant_pointer_keeps_its_variable_subscript()
    test_exploit_locally_constant_pointer_folds_while_its_subscript_is_unwritten()
    test_exploit_locally_constant_not_kept_across_a_call()
    test_exploit_locally_constant_component_not_kept_after_whole_struct_write()
    test_real4_parameter_element_keeps_its_value_when_widened()
    test_real_value_in_an_integer_parameter_array_stays_a_read()


def test_exploit_locally_constant_array_elements():
    """A scalar element written a constant is substituted where it is read."""
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
subroutine main
  implicit none
  integer :: iarr(4) = 0
  real :: rarr(4, 4) = 0.0

  iarr(2) = 7
  iarr(3) = iarr(2)

  rarr(1, 1) = 3.2
  rarr(2:3, 1) = rarr(1, 1)
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    got = optimizations.exploit_locally_constant_variables(parse_and_improve(sources)).tofortran()
    want = """
SUBROUTINE main
  IMPLICIT NONE
  INTEGER :: iarr(4) = 0
  REAL :: rarr(4, 4) = 0.0
  iarr(2) = 7
  iarr(3) = 7
  rarr(1, 1) = 3.2
  rarr(2 : 3, 1) = 3.2
END SUBROUTINE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_exploit_locally_constant_struct_element_components():
    """Elements and nested indexed components of a local struct are substituted."""
    sources, _ = (
        SourceCodeBuilder()
        .add_file("""
subroutine main
  implicit none
  type bar
    integer :: iarr(4) = 0
    real :: rarr(4, 4) = 0.0
    real :: scalar
  end type bar
  type foo
    integer :: iarr(6) = 0
    type(bar) :: baz(3)
  end type foo
  type(foo) :: quux

  quux % iarr(2) = 7
  quux % iarr(1) = quux % iarr(2)

  quux % baz(3) % scalar = 6.8
  quux % baz(2) % iarr(4) = 9
  quux % baz(2) % rarr(3, 2) = 3.2
  quux % baz(1) % rarr(1, 1) = quux % baz(3) % scalar
  quux % iarr(3) = quux % baz(2) % iarr(4)
  quux % baz(1) % rarr(2, 1) = quux % baz(2) % rarr(3, 2)
end subroutine main
""")
        .check_with_gfortran()
        .get()
    )
    got = optimizations.exploit_locally_constant_variables(parse_and_improve(sources)).tofortran()
    want = """
SUBROUTINE main
  IMPLICIT NONE
  TYPE :: bar
    INTEGER :: iarr(4) = 0
    REAL :: rarr(4, 4) = 0.0
    REAL :: scalar
  END TYPE bar
  TYPE :: foo
    INTEGER :: iarr(6) = 0
    TYPE(bar) :: baz(3)
  END TYPE foo
  TYPE(foo) :: quux
  quux % iarr(2) = 7
  quux % iarr(1) = 7
  quux % baz(3) % scalar = 6.8
  quux % baz(2) % iarr(4) = 9
  quux % baz(2) % rarr(3, 2) = 3.2
  quux % baz(1) % rarr(1, 1) = 6.8
  quux % iarr(3) = 9
  quux % baz(1) % rarr(2, 1) = 3.2
END SUBROUTINE main
""".strip()
    assert got == want
    SourceCodeBuilder().add_file(got).check_with_gfortran()


def test_exploit_locally_constant_element_kept_across_a_sibling_write():
    """Writing one element leaves the constants of the others standing."""
    line = folded_result("""
subroutine main(v, x)
  implicit none
  real, intent(in) :: v
  real, intent(out) :: x
  real :: arr(4)
  arr(2) = 7.
  arr(3) = v
  x = arr(2)
end subroutine main
""")
    assert line == "x = 7.0"


def test_exploit_locally_constant_element_not_kept_after_a_variable_subscript_write():
    """``arr(i) = ...`` may overwrite any element, so no element keeps its value."""
    line = folded_result("""
subroutine main(n, v, x)
  implicit none
  integer, intent(in) :: n
  real, intent(in) :: v
  real, intent(out) :: x
  real :: arr(4)
  arr(2) = 7.
  arr(n) = v
  x = arr(2)
end subroutine main
""")
    assert line == "x = arr(2)"


def test_exploit_locally_constant_element_not_kept_after_a_section_write():
    """A section write reaches every element it spans."""
    line = folded_result("""
subroutine main(v, x)
  implicit none
  real, intent(in) :: v
  real, intent(out) :: x
  real :: arr(4)
  arr(2) = 7.
  arr(1:3) = v
  x = arr(2)
end subroutine main
""")
    assert line == "x = arr(2)"


def test_exploit_locally_constant_element_not_kept_after_a_whole_array_write():
    """Assigning the whole array replaces its elements."""
    line = folded_result("""
subroutine main(v, x)
  implicit none
  real, intent(in) :: v
  real, intent(out) :: x
  real :: arr(4)
  arr(2) = 7.
  arr = v
  x = arr(2)
end subroutine main
""")
    assert line == "x = arr(2)"


def test_exploit_locally_constant_element_not_kept_after_a_containing_component_write():
    """Writing a struct array component replaces the elements inside it."""
    line = folded_result("""
subroutine main(u, x)
  implicit none
  type bar
    integer :: iarr(4)
  end type bar
  type foo
    type(bar) :: baz(3)
  end type foo
  type(foo), intent(in) :: u
  integer, intent(out) :: x
  type(foo) :: s
  s % baz(2) % iarr(4) = 9
  s % baz(2) = u % baz(1)
  x = s % baz(2) % iarr(4)
end subroutine main
""")
    assert line == "x = s % baz(2) % iarr(4)"


def test_exploit_locally_constant_element_not_kept_after_a_whole_component_array_write():
    """``quux % iarr = ...`` replaces every element of that component."""
    line = folded_result("""
subroutine main(x)
  implicit none
  integer, intent(out) :: x
  type foo
    integer :: iarr(4)
  end type foo
  type(foo) :: quux
  quux % iarr(2) = 7
  quux % iarr = 0
  x = quux % iarr(2)
end subroutine main
""")
    assert line == "x = quux % iarr(2)"


def test_exploit_locally_constant_element_not_kept_after_a_containing_component_overwrite():
    """``quux % baz = ...`` replaces the whole component, elements and all."""
    line = folded_result("""
subroutine main(u, x)
  implicit none
  type bar
    integer :: iarr(4)
  end type bar
  type foo
    type(bar) :: baz
  end type foo
  type(foo), intent(in) :: u
  integer, intent(out) :: x
  type(foo) :: quux
  quux % baz % iarr(2) = 7
  quux % baz = u % baz
  x = quux % baz % iarr(2)
end subroutine main
""")
    assert line == "x = quux % baz % iarr(2)"


def test_exploit_locally_constant_element_survives_a_whole_component_write_to_another():
    """A whole-component write covers only the component it names."""
    line = folded_result("""
subroutine main(x)
  implicit none
  integer, intent(out) :: x
  type foo
    integer :: iarr(4)
    integer :: jarr(4)
  end type foo
  type(foo) :: quux
  quux % iarr(2) = 7
  quux % jarr = 0
  x = quux % iarr(2)
end subroutine main
""")
    assert line == "x = 7"


def test_exploit_locally_constant_element_not_kept_after_a_deep_whole_component_write():
    """The component a write names may sit below the first path step."""
    line = folded_result("""
subroutine main(x)
  implicit none
  integer, intent(out) :: x
  type bar
    integer :: iarr(4)
  end type bar
  type foo
    type(bar) :: baz
  end type foo
  type(foo) :: quux
  quux % baz % iarr(2) = 7
  quux % baz % iarr = 0
  x = quux % baz % iarr(2)
end subroutine main
""")
    assert line == "x = quux % baz % iarr(2)"


def test_exploit_locally_constant_element_of_a_struct_array_element_not_kept():
    """``quux % bazs(2) % iarr = ...`` replaces that array, elements and all."""
    line = folded_result("""
subroutine main(x)
  implicit none
  integer, intent(out) :: x
  type bar
    integer :: iarr(4)
  end type bar
  type foo
    type(bar) :: bazs(3)
  end type foo
  type(foo) :: quux
  quux % bazs(2) % iarr(4) = 9
  quux % bazs(2) % iarr = 0
  x = quux % bazs(2) % iarr(4)
end subroutine main
""")
    assert line == "x = quux % bazs(2) % iarr(4)"


def test_exploit_locally_constant_whole_component_array_write_is_not_a_scalar():
    """``quux % bazs(2) % iarr = 9`` names a whole array, not one element.

    Before the fix it was tracked as a scalar constant under the same key, so
    reading the array back folded to the scalar -- right for this body, wrong
    as soon as any element is read, and it kept ``7`` alive below ``iarr``.
    """
    line = folded_result("""
subroutine main(x)
  implicit none
  integer, intent(out) :: x
  type bar
    integer :: iarr(4)
  end type bar
  type foo
    type(bar) :: bazs(3)
  end type foo
  type(foo) :: quux
  quux % bazs(2) % iarr(1) = 7
  quux % bazs(2) % iarr = 9
  x = quux % bazs(2) % iarr(1)
end subroutine main
""")
    assert line == "x = quux % bazs(2) % iarr(1)"


def test_exploit_locally_constant_does_not_alias_sibling_components_of_one_type():
    """Two components declared together as ``type(bar) :: baz, qux`` are distinct
    variables, though both resolve to the same member spec ``bar % scalar``.

    Keying a tracked component by that resolved spec conflated them, so the
    second write overwrote the first's constant -- a silent wrong answer.
    """
    line = folded_result("""
subroutine main(x)
  implicit none
  integer, intent(out) :: x
  type bar
    integer :: scalar
  end type bar
  type foo
    type(bar) :: baz, qux
  end type foo
  type(foo) :: quux
  quux % baz % scalar = 7
  quux % qux % scalar = 3
  x = quux % baz % scalar
end subroutine main
""")
    assert line == "x = 7"


def test_exploit_locally_constant_sibling_component_write_keeps_the_other():
    """The reverse order must fold too: ``qux`` must not disturb ``baz``."""
    line = folded_result("""
subroutine main(x)
  implicit none
  integer, intent(out) :: x
  type bar
    integer :: scalar
  end type bar
  type foo
    type(bar) :: baz, qux
  end type foo
  type(foo) :: quux
  quux % qux % scalar = 3
  quux % baz % scalar = 7
  x = quux % qux % scalar
end subroutine main
""")
    assert line == "x = 3"


def test_exploit_locally_constant_not_kept_under_a_whole_sibling_component_write():
    """A whole-component write to one sibling replaces only that sibling."""
    line = folded_result("""
subroutine main(x)
  implicit none
  integer, intent(out) :: x
  type bar
    integer :: scalar
  end type bar
  type foo
    type(bar) :: baz, qux
  end type foo
  type(foo) :: quux
  type(bar) :: u
  quux % baz % scalar = 7
  quux % baz = u
  x = quux % baz % scalar
end subroutine main
""")
    assert line == "x = quux % baz % scalar"


def test_exploit_locally_constant_struct_array_broadcast_is_not_a_scalar():
    """``quux % bazs % scalar = 7`` broadcasts over the elements of ``bazs``.

    It stores one value per element, so it cannot be a single tracked constant:
    treating it as one left ``7`` alive after ``quux % bazs(2) % scalar = 3``
    and folded ``x = quux % bazs % scalar`` -- a whole array -- to the scalar 7.
    """
    line = folded_result("""
subroutine main(x)
  implicit none
  integer, intent(out) :: x(3)
  type bar
    integer :: scalar
  end type bar
  type foo
    type(bar) :: bazs(3)
  end type foo
  type(foo) :: quux
  quux % bazs % scalar = 7
  quux % bazs(2) % scalar = 3
  x = quux % bazs % scalar
end subroutine main
""")
    assert line == "x = quux % bazs % scalar"


def test_exploit_locally_constant_scalar_component_of_a_struct_array_element_is_kept():
    """The broadcast may stay unfolded, but each element's own scalar still folds."""
    line = folded_result("""
subroutine main(x)
  implicit none
  integer, intent(out) :: x
  type bar
    integer :: scalar
  end type bar
  type foo
    type(bar) :: bazs(3)
  end type foo
  type(foo) :: quux
  quux % bazs(2) % scalar = 3
  x = quux % bazs(2) % scalar
end subroutine main
""")
    assert line == "x = 3"


def test_exploit_locally_constant_broadcast_drops_the_element_written_before_it():
    """``quux % bazs % scalar = 7`` overwrites every element, including one
    whose own constant was tracked -- so that element's constant must go."""
    line = folded_result("""
subroutine main(x)
  implicit none
  integer, intent(out) :: x
  type bar
    integer :: scalar
  end type bar
  type foo
    type(bar) :: bazs(3)
  end type foo
  type(foo) :: quux
  quux % bazs(2) % scalar = 3
  quux % bazs % scalar = 7
  x = quux % bazs(2) % scalar
end subroutine main
""")
    assert line == "x = quux % bazs(2) % scalar"


def test_exploit_locally_constant_whole_struct_array_write_drops_its_elements():
    """``quux % bazs = u`` replaces every element, subscripts and all."""
    line = folded_result("""
subroutine main(x)
  implicit none
  integer, intent(out) :: x
  type bar
    integer :: scalar
  end type bar
  type foo
    type(bar) :: bazs(3)
  end type foo
  type(foo) :: quux
  type(bar) :: u
  quux % bazs(2) % scalar = 3
  quux % bazs = u
  x = quux % bazs(2) % scalar
end subroutine main
""")
    assert line == "x = quux % bazs(2) % scalar"
