# -*- coding: utf-8 -*-
"""ALMDE optimization functions."""
import datetime
import os
import random
import time
import numpy as np
from CEC2017 import cec17_test_func
from CEC2022 import cec22_test_func, cec22_eval_pop, FSTAR as CEC22_FSTAR

_umath_mod = getattr(getattr(np, "_core", None) or np.core, "umath", None)
_fast_clip = getattr(_umath_mod, "clip", np.clip)

looptimes = 30
mx = 1
Upper_Limit = 100
Lower_Limit = -100
CEC22_MAXFES = {10: 200000, 20: 1000000}
SUITES = [
    {
        "name": "CEC2017",
        "dims": [10, 30, 50, 100],
        "funcs": [i for i in range(1, 31) if i != 2],
    },
    {
        "name": "CEC2022",
        "dims": [10, 20],
        "funcs": list(range(1, 13)),
    },
]

# VARIANT: ALMDE | rand1 | best1 | noO1 | noO2 | noO3 | fixed | mpaF | mpaCR
VARIANT = "ALMDE"
DVARS = 10
func_num = 1
suite_name = "CEC2017"
N_init = 5 * DVARS
N_min = 4
N_size = N_init
History_Size = N_size
Hist_ptr = 0
current_FES = 0
generation = 0
max_fes_run = 1
count = 0
BOUND_MODE = "random"
F_LO = 0.1
F_HI = 0.9

X_pop = None
Fitness_C = None
U_Fitness_C = None
g_best_pop = None
g_best_Fitness = None
Elite_size = None
Elite_X_pop = None
Elite_Fitness_C = None
U_X_pop = None
Mutation_X_pop = None
L_1D = np.ones([1, DVARS]) * Lower_Limit
U_1D = np.ones([1, DVARS]) * Upper_Limit

_arange_D = np.arange(DVARS)
_archive_buf = None
_archive_len = 0
_archive_ref = None


def max_fes_of(suite, dim):
    """Return the evaluation budget for a benchmark suite."""
    return 10000 * int(dim)


def optimum_of(suite, fn):
    """Return the known optimum for a benchmark function."""
    if suite == "CEC2022":
        return CEC22_FSTAR[fn]
    return 100.0 * fn


def eval_one(vector, f):
    """Evaluate one candidate solution."""
    if suite_name == "CEC2022":
        cec22_test_func(vector, f, DVARS, mx, func_num)
    else:
        cec17_test_func(vector, f, DVARS, mx, func_num)


def setup_dim(dim):
    """Set dimension-dependent population and bounds."""
    global DVARS, N_init, N_min, N_size, History_Size, L_1D, U_1D, _arange_D
    DVARS = int(dim)
    N_init = 5 * DVARS
    N_min = 4
    N_size = N_init
    History_Size = N_size
    L_1D = np.ones([1, DVARS]) * Lower_Limit
    U_1D = np.ones([1, DVARS]) * Upper_Limit
    _arange_D = np.arange(DVARS)


def initialize():
    """Initialize the population and control parameters."""
    global X_pop, Fitness_C, Elite_X_pop, Elite_Fitness_C
    global g_best_Fitness, g_best_pop, U_Fitness_C, Mutation_X_pop
    global pre_X_pop, pre_Fitness_C
    global Elite_F1, Elite_F2, Elite_F3, Elite_CR
    global F1, F2, F3, CR
    global Elite_size, N_size, count
    global archive_X, archive_Fitness
    global _arange_D, _archive_buf, _archive_len, _archive_ref

    N_size = N_init
    Elite_size = max(2, int(N_size / 2))
    count = 0
    archive_X = []
    archive_Fitness = []
    _archive_ref = archive_X
    _archive_len = 0
    _archive_buf = np.empty((max(N_init, 1), DVARS), dtype=np.float64)
    if _arange_D.shape[0] != DVARS:
        _arange_D = np.arange(DVARS)

    F1 = np.random.rand(N_size, 1)
    F2 = np.random.rand(N_size, 1)
    F3 = np.random.rand(N_size, 1)
    CR = np.full((N_size, 1), 0.5, dtype=np.float64)
    if VARIANT in ("fixed", "mpaCR"):
        F1 = np.full((N_size, 1), 0.5, dtype=np.float64)
        F2 = np.full((N_size, 1), 0.5, dtype=np.float64)
        F3 = np.full((N_size, 1), 0.5, dtype=np.float64)
    if VARIANT == "fixed":
        CR = np.full((N_size, 1), 0.9, dtype=np.float64)
    elif VARIANT == "mpaF":
        CR = np.full((N_size, 1), 0.5, dtype=np.float64)

    Elite_F1 = np.ones((Elite_size, 1), dtype=np.float64)
    Elite_F2 = np.ones((Elite_size, 1), dtype=np.float64)
    Elite_F3 = np.ones((Elite_size, 1), dtype=np.float64)
    Elite_CR = np.ones((Elite_size, 1), dtype=np.float64)

    pre_X_pop = np.ones((N_size, DVARS), dtype=np.float64)
    pre_Fitness_C = np.zeros((N_size, 1), dtype=np.float64)
    Mutation_X_pop = np.ones((N_size, DVARS), dtype=np.float64)

    Elite_Fitness_C = np.full((Elite_size, 1), 999999999999999.0, dtype=np.float64)
    U_Fitness_C = np.zeros((N_size, 1), dtype=np.float64)

    R_ND = np.random.rand(N_size, DVARS)
    X_pop = (Upper_Limit - Lower_Limit) * R_ND + L_1D

    Elite_X_pop = np.zeros((Elite_size, DVARS), dtype=np.float64)
    Fitness_C = np.zeros((N_size, 1), dtype=np.float64)
    g_best_Fitness = 999999999999999
    g_best_pop = np.ones((1, DVARS), dtype=np.float64)


def evaluate():
    """Evaluate the current population."""
    f = [0]
    global Fitness_C
    if suite_name == "CEC2022":
        Fitness_C[:, 0] = cec22_eval_pop(X_pop, DVARS, func_num)
        return
    eval_fn = eval_one
    pop = X_pop
    fit = Fitness_C
    for mem in range(N_size):
        eval_fn(pop[mem].copy(), f)
        fit[mem, 0] = f[0]


def keep_the_best():
    """Update the best solution found."""
    global Fitness_C, g_best_Fitness, g_best_pop
    cur_best_index = Fitness_C.argmin(axis=0)
    cur_best = Fitness_C[cur_best_index[0]]
    if cur_best < g_best_Fitness:
        g_best_Fitness = cur_best.copy()
        g_best_pop = X_pop[cur_best_index]


def get_elite_pop():
    """Select elite individuals for matrix learning."""
    global Elite_X_pop, Elite_Fitness_C
    global Elite_F1, Elite_F2, Elite_F3, Elite_CR
    global Elite_size

    # paper: P = max(2, round(N/2 * (2 - G/Gmax))), G/Gmax -> FES/FES_max
    frac = 0.0
    if max_fes_run > 0:
        frac = min(1.0, current_FES / float(max_fes_run))
    Elite_size = max(2, int(round((N_size / 2.0) * (2.0 - frac))))

    n_pop = X_pop.shape[0]
    n_el = Elite_X_pop.shape[0]
    total = n_pop + n_el
    combine_fit = np.empty(total, dtype=np.float64)
    combine_fit[:n_pop] = Fitness_C[:, 0]
    combine_fit[n_pop:] = Elite_Fitness_C[:, 0]

    valid_size = total if total < Elite_size else Elite_size
    top_idx = combine_fit.argsort()[:valid_size]

    Elite_X_pop = np.concatenate((X_pop, Elite_X_pop), axis=0)[top_idx]
    Elite_Fitness_C = combine_fit[top_idx].reshape(valid_size, 1)
    Elite_F1 = np.concatenate((F1, Elite_F1), axis=0)[top_idx]
    Elite_F2 = np.concatenate((F2, Elite_F2), axis=0)[top_idx]
    Elite_F3 = np.concatenate((F3, Elite_F3), axis=0)[top_idx]
    Elite_CR = np.concatenate((CR, Elite_CR), axis=0)[top_idx]


def Mutation_new():
    """Generate mutant solutions from matrix learning operators."""
    global Mutation_X_pop
    global F1_shake, F2_shake, F3_shake

    n_sz = N_size
    d_sz = DVARS
    shape_n1 = (n_sz, 1)
    clip = _fast_clip

    F1_shake = F1 + 0.1 * np.random.standard_normal(shape_n1)
    clip(F1_shake, 0.1, 0.9, out=F1_shake)
    F2_shake = F2 + 0.1 * np.random.standard_normal(shape_n1)
    clip(F2_shake, 0.1, 0.9, out=F2_shake)
    F3_shake = F3 + 0.1 * np.random.standard_normal(shape_n1)
    clip(F3_shake, 0.1, 0.9, out=F3_shake)
    if VARIANT in ("fixed", "mpaCR"):
        F1_shake = np.full(shape_n1, 0.5, dtype=np.float64)
        F2_shake = np.full(shape_n1, 0.5, dtype=np.float64)
        F3_shake = np.full(shape_n1, 0.5, dtype=np.float64)

    if VARIANT == "rand1":
        r1 = np.empty(n_sz, dtype=int)
        r2 = np.empty(n_sz, dtype=int)
        r3 = np.empty(n_sz, dtype=int)
        all_idx = np.arange(n_sz)
        for i in range(n_sz):
            cand = np.delete(all_idx, i)
            pick = np.random.choice(cand, 3, replace=False)
            r1[i], r2[i], r3[i] = pick
        Mutation_X_pop = X_pop[r1] + F1_shake * (X_pop[r2] - X_pop[r3])
    elif VARIANT == "best1":
        cur_best_index = int(Fitness_C.argmin(axis=0)[0])
        best_pop_Mat = X_pop[cur_best_index:cur_best_index + 1]
        r1 = np.empty(n_sz, dtype=int)
        r2 = np.empty(n_sz, dtype=int)
        all_idx = np.arange(n_sz)
        for i in range(n_sz):
            cand = np.delete(all_idx, i)
            pick = np.random.choice(cand, 2, replace=False)
            r1[i], r2[i] = pick
        Mutation_X_pop = best_pop_Mat + F1_shake * (X_pop[r1] - X_pop[r2])
    else:
        SEL_IND2 = np.random.permutation(n_sz)
        X_SEL2 = X_pop[SEL_IND2]

        cur_best_index = int(Fitness_C.argmin(axis=0)[0])
        l_best_pop = X_pop[cur_best_index:cur_best_index + 1]

        curr_elite_len = Elite_X_pop.shape[0]
        a_idx = np.random.randint(0, curr_elite_len, size=n_sz)

        B_Mat = np.random.rand(n_sz, curr_elite_len)
        B_Mat /= B_Mat.sum(axis=1, keepdims=True)

        arch_len = len(archive_X)
        total_len = n_sz + arch_len
        union_indices = np.random.randint(0, total_len, n_sz)
        if arch_len == 0:
            X_Union_Random = X_pop[union_indices]
        elif _archive_ref is archive_X and _archive_len == arch_len and _archive_buf is not None:
            m_arch = union_indices >= n_sz
            if not m_arch.any():
                X_Union_Random = X_pop[union_indices]
            elif m_arch.all():
                X_Union_Random = _archive_buf[union_indices - n_sz]
            else:
                X_Union_Random = np.empty((n_sz, d_sz), dtype=np.float64)
                m_pop = ~m_arch
                X_Union_Random[m_pop] = X_pop[union_indices[m_pop]]
                X_Union_Random[m_arch] = _archive_buf[union_indices[m_arch] - n_sz]
        else:
            pop_union = np.vstack((X_pop, np.array(archive_X)))
            X_Union_Random = pop_union[union_indices, :]

        Term1 = Elite_X_pop[a_idx]
        Term1 -= l_best_pop
        Term1 *= F1_shake

        Term2 = B_Mat.dot(Elite_X_pop)
        Term2 -= X_SEL2
        Term2 *= F2_shake

        Term3 = X_Union_Random
        Term3 -= X_pop
        Term3 *= F3_shake

        if VARIANT == "noO1":
            Term1 *= 0.0
        elif VARIANT == "noO2":
            Term2 *= 0.0
        elif VARIANT == "noO3":
            Term3 *= 0.0

        Mutation_X_pop = X_pop + Term1
        Mutation_X_pop += Term2
        Mutation_X_pop += Term3

    if BOUND_MODE == "clip":
        clip(Mutation_X_pop, Lower_Limit, Upper_Limit, out=Mutation_X_pop)
    elif BOUND_MODE == "mid":
        lo = Mutation_X_pop < Lower_Limit
        hi = Mutation_X_pop > Upper_Limit
        if lo.any():
            Mutation_X_pop[lo] = 0.5 * (X_pop[lo] + Lower_Limit)
        if hi.any():
            Mutation_X_pop[hi] = 0.5 * (X_pop[hi] + Upper_Limit)
    else:
        R_ND = np.random.rand(n_sz, d_sz)
        out = Mutation_X_pop > Upper_Limit
        out |= Mutation_X_pop < Lower_Limit
        if out.any():
            rows, cols = out.nonzero()
            Mutation_X_pop[rows, cols] = (Upper_Limit - Lower_Limit) * R_ND[rows, cols] + L_1D[0, cols]


def Crossover():
    """Combine mutant and current solutions."""
    global U_X_pop, CR_shake, _arange_D
    n_sz = N_size
    d_sz = DVARS
    if _arange_D.shape[0] != d_sz:
        _arange_D = np.arange(d_sz)
    CR_shake = CR + 0.1 * np.random.standard_normal((n_sz, 1))
    _fast_clip(CR_shake, 0.1, 0.9, out=CR_shake)
    if VARIANT == "fixed":
        CR_shake = np.full((n_sz, 1), 0.9, dtype=np.float64)
    elif VARIANT == "mpaF":
        CR_shake = np.full((n_sz, 1), 0.5, dtype=np.float64)
    R_Crossover_ND = np.random.rand(n_sz, d_sz)
    d_rand_Mat = np.random.randint(0, d_sz, size=(n_sz, d_sz))
    PC_Mat = R_Crossover_ND <= CR_shake
    PC_Mat |= (d_rand_Mat == _arange_D)
    U_X_pop = np.where(PC_Mat, Mutation_X_pop, X_pop)


def evaluate_U_X_pop():
    """Evaluate trial solutions."""
    f = [0]
    global U_Fitness_C
    if suite_name == "CEC2022":
        vals = cec22_eval_pop(U_X_pop, DVARS, func_num)
        U_Fitness_C = vals.reshape(-1, 1)
        return
    eval_fn = eval_one
    u_pop = U_X_pop
    temp_U_Fit = np.empty((N_size, 1), dtype=np.float64)
    for mem in range(N_size):
        eval_fn(u_pop[mem].copy(), f)
        temp_U_Fit[mem, 0] = f[0]
    U_Fitness_C = temp_U_Fit


def Selection():
    """Retain improved solutions."""
    global X_pop, Fitness_C, pre_X_pop, pre_Fitness_C
    global archive_X, archive_Fitness
    global _archive_buf, _archive_len, _archive_ref

    pre_X_pop = X_pop.copy()
    pre_Fitness_C = Fitness_C.copy()
    replaced_indices = (U_Fitness_C[:, 0] < Fitness_C[:, 0]).nonzero()[0]
    n_rep = replaced_indices.size

    synced = (_archive_ref is archive_X and _archive_len == len(archive_X)
              and _archive_buf is not None and _archive_buf.shape[1] == DVARS)

    if n_rep:
        if synced:
            need = _archive_len + n_rep
            if need > _archive_buf.shape[0]:
                new_cap = max(need, _archive_buf.shape[0] * 2)
                new_buf = np.empty((new_cap, DVARS), dtype=np.float64)
                if _archive_len:
                    new_buf[:_archive_len] = _archive_buf[:_archive_len]
                _archive_buf = new_buf
            _archive_buf[_archive_len:need] = X_pop[replaced_indices]
            _archive_len = need

        archive_X.extend(pre_X_pop[replaced_indices])

        while len(archive_X) > N_init:
            idx_to_remove = random.randint(0, len(archive_X) - 1)
            archive_X.pop(idx_to_remove)
            if synced:
                last = _archive_len - 1
                if idx_to_remove < last:
                    _archive_buf[idx_to_remove:last] = _archive_buf[idx_to_remove + 1:_archive_len]
                _archive_len = last

        X_pop[replaced_indices] = U_X_pop[replaced_indices]
        Fitness_C[replaced_indices] = U_Fitness_C[replaced_indices]
    else:
        while len(archive_X) > N_init:
            idx_to_remove = random.randint(0, len(archive_X) - 1)
            archive_X.pop(idx_to_remove)
            if synced:
                last = _archive_len - 1
                if idx_to_remove < last:
                    _archive_buf[idx_to_remove:last] = _archive_buf[idx_to_remove + 1:_archive_len]
                _archive_len = last


def State_Estimation():
    """Adapt control parameters from search feedback."""
    global count, F1, F2, F3, CR
    if VARIANT == "fixed":
        return
    MSAK_ND = Fitness_C < pre_Fitness_C

    if generation == 0:
        count = 0
    gen = 10

    if MSAK_ND.any():
        count = count + 1
        if count == gen - 1:
            c = 1.0 / gen
            count = 0
        else:
            add_c = Fitness_C / (Fitness_C.sum() + 1e-12)
            c = (count - 1) / float(gen) + add_c
            np.minimum(c, 1.0, out=c)

        f1m = F1_shake * MSAK_ND
        succ_F1 = (f1m * f1m).sum() / (f1m.sum() + 1e-12)
        f2m = F2_shake * MSAK_ND
        succ_F2 = (f2m * f2m).sum() / (f2m.sum() + 1e-12)
        f3m = F3_shake * MSAK_ND
        succ_F3 = (f3m * f3m).sum() / (f3m.sum() + 1e-12)
        crm = CR_shake * MSAK_ND
        succ_CR = (crm * crm).sum() / (crm.sum() + 1e-12)

        one_minus_c = 1.0 - c
        if VARIANT != "mpaCR":
            if VARIANT != "noO1":
                F1 = one_minus_c * F1 + c * succ_F1
            if VARIANT != "noO2":
                F2 = one_minus_c * F2 + c * succ_F2
            if VARIANT != "noO3":
                F3 = one_minus_c * F3 + c * succ_F3
        if VARIANT != "mpaF":
            CR = one_minus_c * CR + c * succ_CR
    else:
        if VARIANT != "mpaCR":
            F1 = np.random.rand(N_size, 1)
            F2 = np.random.rand(N_size, 1)
            F3 = np.random.rand(N_size, 1)

    clip = _fast_clip
    clip(F1, 0.1, 0.9, out=F1)
    clip(F2, 0.1, 0.9, out=F2)
    clip(F3, 0.1, 0.9, out=F3)
    clip(CR, 0.1, 0.9, out=CR)
    if VARIANT == "mpaF":
        CR[:] = 0.5
    if VARIANT == "mpaCR":
        F1[:] = 0.5
        F2[:] = 0.5
        F3[:] = 0.5


def _reduce_population(max_fes):
    """Linear N reduction after the first 20% FES, N_init -> N_min."""
    global N_size, X_pop, Fitness_C, F1, F2, F3, CR, current_FES
    progress = current_FES / float(max(max_fes, 1))
    keep_ratio = 0.20
    if progress < keep_ratio:
        plan_N = N_init
    else:
        new_prog = (progress - keep_ratio) / (1.0 - keep_ratio)
        plan_N = int(round(N_min + (N_init - N_min) * (1.0 - new_prog)))
    if plan_N < N_min:
        plan_N = N_min
    if N_size <= plan_N:
        return
    keep_idx = Fitness_C[:, 0].argsort()[:plan_N]
    N_size = int(plan_N)
    X_pop = X_pop[keep_idx, :]
    Fitness_C = Fitness_C[keep_idx, :]
    F1 = F1[keep_idx, :]
    F2 = F2[keep_idx, :]
    F3 = F3[keep_idx, :]
    CR = CR[keep_idx, :]


def ramde_one_run(max_fes):
    """Run ALMDE under an evaluation budget with linear population reduction."""
    global current_FES, generation, N_size, max_fes_run
    global X_pop, Fitness_C, F1, F2, F3, CR, U_Fitness_C
    global g_best_Fitness, BEST_HIST, FES_HIST

    current_FES = 0
    generation = 0
    max_fes_run = max_fes
    BEST_HIST = []
    FES_HIST = []
    initialize()
    evaluate()
    current_FES += N_size
    keep_the_best()
    get_elite_pop()
    BEST_HIST.append(float(g_best_Fitness[0]) if isinstance(g_best_Fitness, np.ndarray) else float(g_best_Fitness))
    FES_HIST.append(int(current_FES))

    while current_FES < max_fes:
        Mutation_new()
        Crossover()
        take = min(N_size, max_fes - current_FES)
        if take == N_size:
            evaluate_U_X_pop()
        else:
            U_Fitness_C = Fitness_C.copy()
            f = [0]
            for i in range(take):
                eval_one(U_X_pop[i].copy(), f)
                U_Fitness_C[i, 0] = f[0]
        current_FES += take
        Selection()
        keep_the_best()
        State_Estimation()
        _reduce_population(max_fes)
        get_elite_pop()
        generation += 1
        BEST_HIST.append(float(g_best_Fitness[0]) if isinstance(g_best_Fitness, np.ndarray) else float(g_best_Fitness))
        FES_HIST.append(int(current_FES))

    best = float(g_best_Fitness[0]) if isinstance(g_best_Fitness, np.ndarray) else float(g_best_Fitness)
    return best - optimum_of(suite_name, func_num)


def save_records(out_dir, algo, suite, dim, fn, fitness_record, time_record):
    """Save fitness and runtime results."""
    max_data = np.max(fitness_record)
    min_data = np.min(fitness_record)
    n = len(fitness_record)
    if n > 2:
        avg_data = (np.sum(fitness_record) - max_data - min_data) / (n - 2)
    else:
        avg_data = np.mean(fitness_record)
    std_diff = np.std(fitness_record)
    avg_time = np.mean(time_record)
    std_time = np.std(time_record)

    print("avg_data:", avg_data)
    print("std_diff:", std_diff)
    print("avg_time: {:.4f}s".format(avg_time))
    print("std_time: {:.4f}s".format(std_time))

    timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    file_path = os.path.join(out_dir, "{}_{}_{}_{}_{}.txt".format(
        suite, dim, fn, algo, timestamp))
    with open(file_path, "w") as f:
        f.write("run\terror\ttime_s\n")
        for i in range(n):
            f.write("{}\t{}\t{:.6f}\n".format(i + 1, fitness_record[i], time_record[i]))
        f.write("min_fitness: " + str(min_data) + "\n")
        f.write("max_fitness: " + str(max_data) + "\n")
        f.write("avg_data: " + str(avg_data) + "\n")
        f.write("std_diff: " + str(std_diff) + "\n")
        f.write("avg_time: {:.6f}\n".format(avg_time))
        f.write("std_time: {:.6f}\n".format(std_time))


def run_suite(suite, dim, funcs):
    """Run all functions in one benchmark suite."""
    global func_num, suite_name
    suite_name = suite
    setup_dim(dim)
    max_fes = max_fes_of(suite, dim)
    out_dir = "RAMDE_{}_{}D".format(suite, dim)
    os.makedirs(out_dir, exist_ok=True)
    print("RAMDE | {} | D={} | MaxFES={} | NP={} | runs={}".format(
        suite, dim, max_fes, N_init, looptimes))

    for fn in funcs:
        func_num = fn
        print("------------------- {} D={} F{} -------------------".format(suite, dim, fn))
        fitness_record = np.zeros(looptimes)
        time_record = np.zeros(looptimes)
        for loop_count in range(looptimes):
            t0 = time.perf_counter()
            err = ramde_one_run(max_fes)
            elapsed = time.perf_counter() - t0
            fitness_record[loop_count] = err
            time_record[loop_count] = elapsed
            print("Run {}: error={}  time={:.4f}s".format(loop_count + 1, err, elapsed))
        save_records(out_dir, "RAMDE", suite, dim, fn, fitness_record, time_record)


if __name__ == "__main__":
    for spec in SUITES:
        for dim in spec["dims"]:
            run_suite(spec["name"], dim, spec["funcs"])
