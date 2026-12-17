# -*- coding: utf-8 -*-
"""ALMDE optimization functions."""
import datetime
import os
import random
import time
import numpy as np
from CEC2017 import cec17_test_func
from CEC2022 import cec22_test_func, cec22_eval_pop, FSTAR as CEC22_FSTAR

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
    global DVARS, N_init, N_min, N_size, History_Size, L_1D, U_1D
    DVARS = int(dim)
    N_init = 5 * DVARS
    N_min = 4
    N_size = N_init
    History_Size = N_size
    L_1D = np.ones([1, DVARS]) * Lower_Limit
    U_1D = np.ones([1, DVARS]) * Upper_Limit


def initialize():
    """Initialize the population and control parameters."""
    global X_pop, Fitness_C, Elite_X_pop, Elite_Fitness_C
    global g_best_Fitness, g_best_pop, U_Fitness_C, Mutation_X_pop
    global pre_X_pop, pre_Fitness_C
    global Elite_F1, Elite_F2, Elite_F3, Elite_CR
    global F1, F2, F3, CR
    global Elite_size, N_size, count
    global archive_X, archive_Fitness

    N_size = N_init
    Elite_size = max(2, int(N_size / 2))
    count = 0
    archive_X = []
    archive_Fitness = []

    F1 = np.random.rand(N_size, 1)
    F2 = np.random.rand(N_size, 1)
    F3 = np.random.rand(N_size, 1)
    CR = 0.5 * np.ones([N_size, 1])
    if VARIANT in ("fixed", "mpaCR"):
        F1 = 0.5 * np.ones([N_size, 1])
        F2 = 0.5 * np.ones([N_size, 1])
        F3 = 0.5 * np.ones([N_size, 1])
    if VARIANT == "fixed":
        CR = 0.9 * np.ones([N_size, 1])
    elif VARIANT == "mpaF":
        CR = 0.5 * np.ones([N_size, 1])

    Elite_F1 = np.ones([Elite_size, 1])
    Elite_F2 = np.ones([Elite_size, 1])
    Elite_F3 = np.ones([Elite_size, 1])
    Elite_CR = np.ones([Elite_size, 1])

    pre_X_pop = np.ones([N_size, DVARS])
    pre_Fitness_C = np.zeros([N_size, 1])
    Mutation_X_pop = np.ones([N_size, DVARS])

    Elite_Fitness_C = np.zeros([Elite_size, 1])
    Elite_Fitness_C[:] = 999999999999999
    U_Fitness_C = np.zeros([N_size, 1])

    Ones_N1 = np.ones([N_size, 1])
    R_ND = np.random.rand(N_size, DVARS)
    X_pop = (Ones_N1 * (Upper_Limit - Lower_Limit)) * R_ND + Ones_N1 * L_1D

    Elite_X_pop = np.zeros([Elite_size, DVARS])
    Fitness_C = np.zeros([N_size, 1])
    g_best_Fitness = 999999999999999
    g_best_pop = np.ones([1, DVARS])


def evaluate():
    """Evaluate the current population."""
    f = [0]
    global Fitness_C
    if suite_name == "CEC2022":
        Fitness_C[:, 0] = cec22_eval_pop(X_pop, DVARS, func_num)
        return
    for mem in range(N_size):
        vector = X_pop[mem].copy()
        eval_one(vector, f)
        Fitness_C[mem] = f[0]


def keep_the_best():
    """Update the best solution found."""
    global Fitness_C, g_best_Fitness, g_best_pop
    cur_best = np.min(Fitness_C, axis=0)
    cur_best_index = np.argmin(Fitness_C, axis=0)
    if cur_best < g_best_Fitness:
        g_best_Fitness = cur_best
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

    combine_matrix_pop = np.concatenate((X_pop, Elite_X_pop), axis=0)
    combine_matrix_fit = np.concatenate((Fitness_C, Elite_Fitness_C), axis=0)
    combine_matrix_F1 = np.concatenate((F1, Elite_F1), axis=0)
    combine_matrix_F2 = np.concatenate((F2, Elite_F2), axis=0)
    combine_matrix_F3 = np.concatenate((F3, Elite_F3), axis=0)
    combine_matrix_CR = np.concatenate((CR, Elite_CR), axis=0)

    sorted_index = np.argsort(combine_matrix_fit, axis=0).reshape(-1)
    valid_size = min(len(sorted_index), Elite_size)
    Elite_X_pop = combine_matrix_pop[sorted_index][:valid_size, :]
    Elite_Fitness_C = combine_matrix_fit[sorted_index][:valid_size, :]
    Elite_F1 = combine_matrix_F1[sorted_index][:valid_size, :]
    Elite_F2 = combine_matrix_F2[sorted_index][:valid_size, :]
    Elite_F3 = combine_matrix_F3[sorted_index][:valid_size, :]
    Elite_CR = combine_matrix_CR[sorted_index][:valid_size, :]


def Mutation_new():
    """Generate mutant solutions from matrix learning operators."""
    global Mutation_X_pop
    global F1_shake, F2_shake, F3_shake

    Ones_N1 = np.ones([N_size, 1])
    Ones_ND = np.ones([N_size, DVARS])

    F1_shake = np.clip(np.random.normal(F1, 0.1), 0.1, 0.9)
    F2_shake = np.clip(np.random.normal(F2, 0.1), 0.1, 0.9)
    F3_shake = np.clip(np.random.normal(F3, 0.1), 0.1, 0.9)
    if VARIANT in ("fixed", "mpaCR"):
        F1_shake = 0.5 * np.ones([N_size, 1])
        F2_shake = 0.5 * np.ones([N_size, 1])
        F3_shake = 0.5 * np.ones([N_size, 1])

    if VARIANT == "rand1":
        r1 = np.zeros(N_size, dtype=int)
        r2 = np.zeros(N_size, dtype=int)
        r3 = np.zeros(N_size, dtype=int)
        all_idx = np.arange(N_size)
        for i in range(N_size):
            cand = np.delete(all_idx, i)
            pick = np.random.choice(cand, 3, replace=False)
            r1[i], r2[i], r3[i] = pick
        Mutation_X_pop = X_pop[r1] + F1_shake * (X_pop[r2] - X_pop[r3])
    elif VARIANT == "best1":
        cur_best_index = int(np.argmin(Fitness_C, axis=0).reshape(-1)[0])
        best_pop_Mat = X_pop[cur_best_index:cur_best_index + 1]
        r1 = np.zeros(N_size, dtype=int)
        r2 = np.zeros(N_size, dtype=int)
        all_idx = np.arange(N_size)
        for i in range(N_size):
            cand = np.delete(all_idx, i)
            pick = np.random.choice(cand, 2, replace=False)
            r1[i], r2[i] = pick
        Mutation_X_pop = best_pop_Mat + F1_shake * (X_pop[r1] - X_pop[r2])
    else:
        SEL_IND2 = np.random.choice(N_size, N_size, replace=False)
        X_SEL2 = X_pop[SEL_IND2.reshape(N_size), :].copy()

        cur_best_index = np.argmin(Fitness_C, axis=0)
        l_best_pop = X_pop[cur_best_index]
        best_pop_Mat = np.expand_dims(l_best_pop[0], 0).repeat(N_size, axis=0).reshape([N_size, DVARS])

        curr_elite_len = Elite_X_pop.shape[0]
        A_Mat = np.zeros((N_size, curr_elite_len))
        A_Mat[np.arange(N_size), np.random.choice(curr_elite_len, N_size)] = 1

        B_Mat = np.random.rand(N_size, curr_elite_len)
        B_Mat = B_Mat / np.sum(B_Mat, axis=1, keepdims=True)

        if len(archive_X) > 0:
            pop_union = np.vstack((X_pop, np.array(archive_X)))
        else:
            pop_union = X_pop
        union_indices = np.random.randint(0, len(pop_union), N_size)
        X_Union_Random = pop_union[union_indices, :]

        Term1 = F1_shake * (A_Mat.dot(Elite_X_pop) - best_pop_Mat)
        Term2 = F2_shake * (B_Mat.dot(Elite_X_pop) - X_SEL2)
        Term3 = F3_shake * (X_Union_Random - X_pop)
        if VARIANT == "noO1":
            Term1 = 0.0 * Term1
        elif VARIANT == "noO2":
            Term2 = 0.0 * Term2
        elif VARIANT == "noO3":
            Term3 = 0.0 * Term3
        Mutation_X_pop = X_pop + Term1 + Term2 + Term3

    Upper_Mat = Upper_Limit * Ones_ND
    Lower_Mat = Lower_Limit * Ones_ND
    if BOUND_MODE == "clip":
        Mutation_X_pop = np.minimum(np.maximum(Mutation_X_pop, Lower_Mat), Upper_Mat)
    elif BOUND_MODE == "mid":
        lo = Mutation_X_pop < Lower_Mat
        hi = Mutation_X_pop > Upper_Mat
        Mutation_X_pop = np.where(lo, 0.5 * (X_pop + Lower_Mat), Mutation_X_pop)
        Mutation_X_pop = np.where(hi, 0.5 * (X_pop + Upper_Mat), Mutation_X_pop)
    else:
        R_ND = np.random.rand(N_size, DVARS)
        Rand_pop = (Ones_N1 * (Upper_Limit - Lower_Limit)) * R_ND + Ones_N1 * L_1D
        Out_Upper_Mat = Mutation_X_pop > Upper_Mat
        Mutation_X_pop = Rand_pop * Out_Upper_Mat + (1 - Out_Upper_Mat) * Mutation_X_pop
        Out_Lower_Mat = Mutation_X_pop < Lower_Mat
        Mutation_X_pop = Rand_pop * Out_Lower_Mat + (1 - Out_Lower_Mat) * Mutation_X_pop


def Crossover():
    """Combine mutant and current solutions."""
    global U_X_pop, CR_shake
    Ones_N_D = np.ones([N_size, DVARS])
    CR_shake = np.clip(np.random.normal(CR, 0.1), 0.1, 0.9)
    if VARIANT == "fixed":
        CR_shake = 0.9 * np.ones([N_size, 1])
    elif VARIANT == "mpaF":
        CR_shake = 0.5 * np.ones([N_size, 1])
    PC_pro_Mat = CR_shake * Ones_N_D
    R_Crossover_ND = np.random.rand(N_size, DVARS)
    d_rand_Mat = np.random.randint(0, DVARS, size=[N_size, DVARS])
    List_1toD = np.arange(0, DVARS)
    List_1toD = np.expand_dims(List_1toD, 0).repeat(N_size, axis=0)
    d_rand_Mat = (d_rand_Mat == List_1toD)
    PC_Mat = (R_Crossover_ND <= PC_pro_Mat)
    PC_Mat = (PC_Mat + d_rand_Mat) > 0
    U_X_pop = PC_Mat * Mutation_X_pop + (1 - PC_Mat) * X_pop


def evaluate_U_X_pop():
    """Evaluate trial solutions."""
    f = [0]
    global U_Fitness_C
    if suite_name == "CEC2022":
        vals = cec22_eval_pop(U_X_pop, DVARS, func_num)
        U_Fitness_C = vals.reshape(-1, 1)
        return
    temp_U_Fit = np.zeros([N_size, 1])
    for mem in range(N_size):
        vector = U_X_pop[mem].copy()
        eval_one(vector, f)
        temp_U_Fit[mem] = f[0]
    U_Fitness_C = temp_U_Fit


def Selection():
    """Retain improved solutions."""
    global X_pop, Fitness_C, pre_X_pop, pre_Fitness_C
    global archive_X, archive_Fitness
    pre_X_pop = X_pop.copy()
    pre_Fitness_C = Fitness_C.copy()
    temp_sel = U_Fitness_C < Fitness_C
    replaced_indices = np.where(temp_sel.reshape(-1))[0]
    for idx in replaced_indices:
        archive_X.append(X_pop[idx].copy())
    while len(archive_X) > N_init:
        idx_to_remove = random.randint(0, len(archive_X) - 1)
        archive_X.pop(idx_to_remove)
    X_pop = temp_sel * U_X_pop + (1 - temp_sel) * X_pop
    Fitness_C = temp_sel * U_Fitness_C + (1 - temp_sel) * Fitness_C


def State_Estimation():
    """Adapt control parameters from search feedback."""
    global count, F1, F2, F3, CR
    if VARIANT == "fixed":
        return
    Ones_N1 = np.ones([N_size, 1])
    MSAK_ND = Fitness_C < pre_Fitness_C
    sum_MASK = np.sum(MSAK_ND)

    if generation == 0:
        count = 0
    gen = 10

    if sum_MASK != 0:
        count = count + 1
        add_c = Fitness_C / (np.sum(Fitness_C) + 1e-12)
        c = (count - 1) / float(gen) + add_c
        if count == gen - 1:
            c = (1.0 / gen) * np.ones([N_size, 1])
            count = 0
        succ_F1 = np.sum(np.square(F1_shake * MSAK_ND)) / (np.sum(F1_shake * MSAK_ND) + 1e-12)
        succ_F2 = np.sum(np.square(F2_shake * MSAK_ND)) / (np.sum(F2_shake * MSAK_ND) + 1e-12)
        succ_F3 = np.sum(np.square(F3_shake * MSAK_ND)) / (np.sum(F3_shake * MSAK_ND) + 1e-12)
        succ_CR = np.sum(np.square(CR_shake * MSAK_ND)) / (np.sum(CR_shake * MSAK_ND) + 1e-12)
        limtc = c > 1
        c = 1 * limtc + c * (1 - limtc)
        if VARIANT != "mpaCR":
            if VARIANT != "noO1":
                F1 = (1 - c) * F1 + c * succ_F1
            if VARIANT != "noO2":
                F2 = (1 - c) * F2 + c * succ_F2
            if VARIANT != "noO3":
                F3 = (1 - c) * F3 + c * succ_F3
        if VARIANT != "mpaF":
            CR = (1 - c) * CR + c * succ_CR
    else:
        if VARIANT != "mpaCR":
            F1 = np.random.rand(N_size, 1)
            F2 = np.random.rand(N_size, 1)
            F3 = np.random.rand(N_size, 1)

    F1 = np.clip(F1, 0.1, 0.9)
    F2 = np.clip(F2, 0.1, 0.9)
    F3 = np.clip(F3, 0.1, 0.9)
    CR = np.clip(CR, 0.1, 0.9)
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
    sorted_idx = np.argsort(Fitness_C.flatten())
    keep_idx = sorted_idx[:plan_N]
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
    BEST_HIST.append(float(np.asarray(g_best_Fitness).reshape(-1)[0]))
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
        BEST_HIST.append(float(np.asarray(g_best_Fitness).reshape(-1)[0]))
        FES_HIST.append(int(current_FES))

    best = float(np.asarray(g_best_Fitness).reshape(-1)[0])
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
