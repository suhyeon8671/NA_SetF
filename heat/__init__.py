"""Set F: 2차원 열방정식의 FTCS, backward Euler, Crank–Nicolson 풀이."""
from .problem import ic1, ic2, exact_pde, exact_semidiscrete, max_err
from .stencil import apply_A, apply_B, dot
from .cg import cg_solve, check_spd
from .steppers import ftcs_step, be_step, cn_step, rannacher_start
from .run import run_ftcs, run_implicit, run_and_measure, ftcs, backward_euler, crank_nicolson
