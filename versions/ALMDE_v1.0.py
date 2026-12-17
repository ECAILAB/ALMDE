import datetime
import os
import random

import numpy as np

from CEC2017 import cec17_test_func
from sklearn.preprocessing import MinMaxScaler
import math
import pandas as pd

# 程序参数
# 迭代次数
generation1 = 3000
# 维度
DVARS = 30
# 测试问题编号
func_num = 1
mx = 1
# 问题上下界
Upper_Limit = 100
Lower_Limit = -100
# GA参数
# 种群数
N_size = 100
CR = 0.5
Pm = 0.9
# 种群
X_pop = np.ones([N_size, DVARS])
# 适应度
Fitness_C = np.zeros([N_size, 1])
U_Fitness_C = np.zeros([N_size, 1])

# 最佳个体
g_best_pop = np.ones([1, DVARS])
g_best_Fitness = 99999999999
# 精英种群
Elite_size = int(N_size / 2)
Elite_X_pop = np.ones([Elite_size, DVARS])
Elite_Fitness_C = np.zeros([Elite_size, 1])
X_pop = np.ones([N_size, DVARS])
U_X_pop = np.ones([N_size, DVARS])
Mutation_X_pop = np.ones([N_size, DVARS])

# 工具向量
Ones_ND = np.ones([N_size, DVARS])
Ones_N1 = np.ones([N_size, 1], int)
Ones_D1 = np.ones([DVARS, 1], int)
Ones_1N = np.ones([1, N_size], int)
Ones_1D = np.ones([1, DVARS], int)
L_1D = np.ones([1, DVARS]) * Lower_Limit
U_1D = np.ones([1, DVARS]) * Upper_Limit


def initialize():  # 初始化种群
    """Initialize the population and control parameters."""
    global X_pop
    global Fitness_C

    global Elite_X_pop
    global Elite_Fitness_C

    global g_best_Fitness
    global g_best_pop
    global U_Fitness_C
    global Mutation_X_pop

    global S_mess
    global pre_S_mess
    global pre_X_pop
    global pre_Fitness_C

    global PM_pro_Mat1
    global PM_pro_Mat2
    global PC_pro_Mat
    global Elite_F1, Elite_F2, Elite_F3, Elite_CR

    Elite_F1 = np.ones([Elite_size, 1])
    Elite_F2 = np.ones([Elite_size, 1])
    Elite_F3 = np.ones([Elite_size, 1])
    Elite_CR = np.ones([Elite_size, 1])

    PM_pro_Mat1 = np.ones([N_size, DVARS])
    PM_pro_Mat2 = np.ones([N_size, DVARS])
    PC_pro_Mat = np.ones([N_size, DVARS])

    pre_X_pop = np.ones([N_size, DVARS])
    pre_Fitness_C = np.zeros([N_size, 1])

    S_mess = 0
    pre_S_mess = 0

    Mutation_X_pop = np.ones([N_size, DVARS])

    # 初始化种群
    Elite_Fitness_C = np.zeros([Elite_size, 1])
    Elite_Fitness_C[:] = 999999999999999
    U_Fitness_C = np.zeros([N_size, 1])
    R_ND = np.random.rand(N_size, DVARS)
    X_pop = (Ones_N1 * (Upper_Limit - Lower_Limit)) * (R_ND) + Ones_N1 * (L_1D)
    Elite_X_pop = np.zeros([Elite_size, DVARS])
    Fitness_C = np.zeros([N_size, 1])
    g_best_Fitness = 999999999999999
    g_best_pop = np.ones([1, DVARS])


def evaluate():  # 评价种群
    """Evaluate the current population."""
    f = [0]
    global Fitness_C
    for mem in range(N_size):
        vector = X_pop[mem].copy()
        cec17_test_func(vector, f, DVARS, mx, func_num)
        Fitness_C[mem] = f[0]


def keep_the_best():  # 保存最佳个体
    """Update the best solution found."""
    global Fitness_C
    global g_best_Fitness
    global g_best_pop
    global X_pop
    global Fitness_C
    # 当前最好值
    cur_best = np.min(Fitness_C, axis=0)
    # 当前最好值编号
    cur_best_index = np.argmin(Fitness_C, axis=0)
    # 如果找到更好值，保存
    if cur_best < g_best_Fitness:
        g_best_Fitness = cur_best
        g_best_pop = X_pop[cur_best_index]
    # else:
    #     cur_worst = np.argmax(Fitness_C, axis=0)
    #     R_1D = np.random.rand( DVARS)
    #     v=((Upper_Limit - Lower_Limit)) * (R_1D) + (L_1D)
    #
    #     X_pop[cur_worst] = v
    #     vector = X_pop[cur_worst].reshape(DVARS)
    #     f = [0]
    #     cec17_test_func(vector, f, DVARS, mx, func_num)
    #     Fitness_C[cur_worst] = f[0]


# 变异操作


def Mutation_new():
    """Generate mutant solutions from matrix learning operators."""
    global Mutation_X_pop
    global Mutation_Fitness_C
    global PM_pro_Mat1
    global PM_pro_Mat2

    global F1_shake
    global F2_shake
    global F3_shake

    # F1 = 0.5
    # F2 = 0.5
    SEL_IND1 = np.random.choice(N_size, N_size, replace=False)
    X_SEL1 = X_pop[SEL_IND1.reshape(N_size), :].copy()
    Fit_SEL1 = Fitness_C[SEL_IND1.reshape(N_size), :].copy()

    SEL_IND2 = np.random.choice(N_size, N_size, replace=False)
    X_SEL2 = X_pop[SEL_IND2.reshape(N_size), :].copy()
    Fit_SEL2 = Fitness_C[SEL_IND2.reshape(N_size), :].copy()

    SEL_IND3 = np.random.choice(N_size, N_size, replace=False)
    X_SEL3 = X_pop[SEL_IND3.reshape(N_size), :].copy()
    Fit_SEL3 = Fitness_C[SEL_IND3.reshape(N_size), :].copy()

    SEL_IND4 = np.random.choice(N_size, N_size, replace=False)
    X_SEL4 = X_pop[SEL_IND4.reshape(N_size), :].copy()
    Fit_SEL4 = Fitness_C[SEL_IND4.reshape(N_size), :].copy()

    # 当前最好值编号
    cur_best_index = np.argmin(Fitness_C, axis=0)
    # 如果找到更好值，保存
    l_best_pop = X_pop[cur_best_index]
    best_pop_Mat = np.expand_dims(l_best_pop[0], 0).repeat(N_size, axis=0).reshape([N_size, DVARS])
   # best_pop_Mat = np.expand_dims(g_best_pop[0], 0).repeat(N_size, axis=0).reshape([N_size, DVARS])

    #  best_pop_Mat = np.expand_dims(g_best_pop[0], 0).repeat(N_size, axis=0).reshape([N_size, DVARS])

    A_Mat = np.zeros((N_size, Elite_size))
    A_Mat[np.arange(N_size), np.random.choice(Elite_size, N_size)] = 1


    # A_Mat = np.random.rand(N_size, Elite_size)
    # A_Mat = A_Mat / np.sum(A_Mat, axis=1, keepdims=True)

    B_Mat = np.random.rand(N_size, Elite_size)
    B_Mat = B_Mat / np.sum(B_Mat, axis=1, keepdims=True)

    C_Mat = np.zeros((N_size, N_size))
    C_Mat[np.arange(N_size), np.random.choice(N_size, N_size)] = 1


    #C_Mat[np.random.choice(N_size, N_size), np.arange(N_size)] = 1
    # 将每列中对应位置设置为1
    # C_Mat[np.arange(N_size), np.random.choice(N_size, N_size, replace=False)] = 1
    # C_Mat = np.random.rand(N_size, N_size)
    # C_Mat = C_Mat / np.sum(C_Mat, axis=1, keepdims=True)

    R_Crossover_ND1 = np.random.rand(N_size, DVARS)
    PM_pro_base1 = F1 * Ones_ND
    PM_pro_base2 = F2 * Ones_ND

    # PM_pro_test = PM_pro_Mat * PM_pro_test_Bool + PM_pro_base * (1 - PM_pro_test_Bool)

    #   Mutation_X_pop = X_pop +left+right
    # Mutation_X_pop = X_pop + F1 * (A_Mat.dot(Elite_X_pop) - X_pop) + F2 * (
    #         B_Mat.dot(Elite_X_pop) - X_SEL3)
    # 原种群+F1*最优种群+F2*随机种群+F3*原种群
    # Mutation_X_pop = X_pop + F1 * (A_Mat.dot(Elite_X_pop) - best_pop_Mat) + F2 * (
    #         B_Mat.dot(Elite_X_pop) - X_SEL2) + F3 * (A_Mat.dot(Elite_X_pop) - X_pop)

    # Mutation_X_pop = best_pop_Mat + F1 * (A_Mat.dot(Elite_X_pop) - best_pop_Mat) + F2 * (
    #         B_Mat.dot(Elite_X_pop) - X_SEL2) + F3 * (A_Mat.dot(Elite_X_pop) - X_SEL3)

    # Mutation_X_pop = X_pop + F1 * (A_Mat.dot(Elite_X_pop) - best_pop_Mat) + F2 * (
    #         B_Mat.dot(Elite_X_pop) - X_SEL2)+F3 * (A_Mat.dot(Elite_X_pop) - X_pop)
    F1_shake = np.ones([N_size, 1])
    F2_shake = np.ones([N_size, 1])
    F3_shake = np.ones([N_size, 1])

    F1_shake[:] = np.random.normal(F1[:], 0.1)
    F2_shake[:] = np.random.normal(F2[:], 0.1)
    F3_shake[:] = np.random.normal(F3[:], 0.1)

    # F1_shake = F1 + 0.1 * np.random.standard_cauchy((N_size, 1))
    # F2_shake = F2 + 0.1 * np.random.standard_cauchy((N_size, 1))
    # F3_shake = F3 + 0.1 * np.random.standard_cauchy((N_size, 1))

    F1_shake = np.clip(F1_shake, 0.1, 0.9)
    F2_shake = np.clip(F2_shake, 0.1, 0.9)
    F3_shake = np.clip(F3_shake, 0.1, 0.9)
    # Mutation_X_pop = X_pop + F1_shake * (A_Mat.dot(Elite_X_pop) - best_pop_Mat) + F2_shake * (
    #         B_Mat.dot(Elite_X_pop) - X_SEL2) + F3_shake * (A_Mat.dot(Elite_X_pop) - X_pop)

    # Mutation_X_pop = X_pop + F1_shake * (A_Mat.dot(Elite_X_pop) - best_pop_Mat) + F2_shake * (
    #         B_Mat.dot(Elite_X_pop) - X_SEL2) +F3_shake * (C_Mat.dot(X_SEL3) - X_pop)


    Mutation_X_pop = X_pop + F1_shake * (A_Mat.dot(Elite_X_pop) - best_pop_Mat) + F2_shake * (
            B_Mat.dot(Elite_X_pop) - X_SEL2) +F3_shake * (C_Mat.dot(X_SEL3) - X_pop)
    #
    # Mutation_X_pop = X_pop + F1_shake * (A_Mat.dot(Elite_X_pop) - best_pop_Mat) + F2_shake * (
    #         B_Mat.dot(Elite_X_pop) - X_SEL2) + F3_shake * (A_Mat.dot(Elite_X_pop) - X_pop)

    #   Mutation_X_pop = X_pop + F1 * (X_SEL2 - X_SEL3)+ F1 * (best_pop_Mat - X_pop)

    # Mutation_X_pop = X_pop + F1 * (A_Mat.dot(Elite_X_pop) - best_pop_Mat) + F2 * (
    #         B_Mat.dot(Elite_X_pop) - X_SEL2) + F3 * (X_SEL1 - X_pop)
    # 边界控制
    R_ND = np.random.rand(N_size, DVARS)
    Rand_pop = (Ones_N1 * (Upper_Limit - Lower_Limit)) * (R_ND) + Ones_N1 * (L_1D)
    Upper_Mat = Upper_Limit * Ones_ND
    Lower_Mat = Lower_Limit * Ones_ND
    # 大于上限的值
    Out_Upper_Mat = Mutation_X_pop > Upper_Mat
    Mutation_X_pop = Rand_pop * Out_Upper_Mat + (1 - Out_Upper_Mat) * Mutation_X_pop

    # 小于下限的
    Rand_pop = (Ones_N1 * (Upper_Limit - Lower_Limit)) * (R_ND) + Ones_N1 * (L_1D)
    Out_Lower_Mat = Mutation_X_pop < Lower_Mat
    Mutation_X_pop = Rand_pop * Out_Lower_Mat + (1 - Out_Lower_Mat) * Mutation_X_pop


def Crossover():
    """Combine mutant and current solutions."""
    global U_X_pop
    global U_Fitness_C
    global PC_pro_Mat
    global CR_shake
    # CR=1

    CR_shake = np.ones([N_size, 1])
    CR_shake[:] = np.random.normal(CR[:], 0.1)

    CR_shake = np.clip(CR_shake, 0.1, 0.9)

    PC_pro_Mat = CR_shake * Ones_ND
    PC_Mat = PC_pro_Mat
    R_Crossover_ND = np.random.rand(N_size, DVARS)
    d_rand_Mat = np.random.choice(DVARS, [N_size, DVARS])
    List_1toD = np.arange(0, DVARS)
    List_1toD = np.expand_dims(List_1toD, 0).repeat(N_size, axis=0)
    d_rand_Mat = (d_rand_Mat == List_1toD)
    PC_Mat = R_Crossover_ND<= PC_Mat
    PC_Mat = (PC_Mat + d_rand_Mat) > 0

    U_X_pop = PC_Mat * Mutation_X_pop + (1 - PC_Mat) * X_pop


def evaluate_U_X_pop():  # 评价新种群
    """Evaluate trial solutions."""
    f = [0]
    global U_Fitness_C
    for mem in range(N_size):
        vector = U_X_pop[mem].copy()
        cec17_test_func(vector, f, DVARS, mx, func_num)
        U_Fitness_C[mem] = f[0]


# 得到精英种群
def get_elite_pop():
    """Select elite individuals for matrix learning."""
    global Elite_X_pop
    global Elite_Fitness_C
    global Elite_F1
    global Elite_F2
    global Elite_F3
    global Elite_CR
    global X_pop

    # 继承上一代的精英种群
    combine_matrix_F1 = np.concatenate((F1, Elite_F1), axis=0)
    combine_matrix_F2 = np.concatenate((F2, Elite_F2), axis=0)
    combine_matrix_F3 = np.concatenate((F3, Elite_F3), axis=0)
    combine_matrix_CR = np.concatenate((CR, Elite_CR), axis=0)
    combine_matrix_pop = np.concatenate((X_pop, Elite_X_pop), axis=0)
    combine_matrix_fit = np.concatenate((Fitness_C, Elite_Fitness_C), axis=0)

    sorted_index = np.argsort(combine_matrix_fit, axis=0)
    sorted_index = sorted_index.reshape(-1)
    sorted_matrix1 = combine_matrix_pop[sorted_index]
    sorted_matrix2 = combine_matrix_fit[sorted_index]

    sorted_matrix3 = combine_matrix_F1[sorted_index]
    sorted_matrix4 = combine_matrix_F2[sorted_index]
    sorted_matrix5 = combine_matrix_F3[sorted_index]
    sorted_matrix6 = combine_matrix_CR[sorted_index]

    Elite_X_pop = sorted_matrix1[:Elite_size, :]
    Elite_Fitness_C = sorted_matrix2[:Elite_size, :]
    Elite_F1 = sorted_matrix3[:Elite_size, :]
    Elite_F2 = sorted_matrix4[:Elite_size, :]
    Elite_F3 = sorted_matrix5[:Elite_size, :]
    Elite_CR = sorted_matrix6[:Elite_size, :]



def Selection():
    """Retain improved solutions."""
    global X_pop
    global Fitness_C
    global pre_X_pop
    global pre_Fitness_C

    pre_X_pop = X_pop

    pre_Fitness_C = Fitness_C

    temp_sel = U_Fitness_C < Fitness_C
    X_pop = temp_sel * U_X_pop + (1 - temp_sel) * X_pop
    Fitness_C = temp_sel * U_Fitness_C + (1 - temp_sel) * Fitness_C
    # X_pop=U_X_pop
    # Fitness_C=U_Fitness_C


def State_Estimation():
    """Adapt control parameters from search feedback."""
    global F1, F2, F3
    global CR
    global c
    global count
    global X_pop
    if generation == 0:
        count = 0
    gen = 10

    MSAK_ND = Fitness_C < pre_Fitness_C
    sum_MASK = np.sum(MSAK_ND)
    if sum_MASK != 0:
        count = count + 1
        add_c = Fitness_C / np.sum(Fitness_C)
        #    add_c = np.clip(add_c, 0, 2)
        c = (count - 1) / gen + add_c

        if count == gen - 1:
            c = (1) / gen * np.ones([N_size, 1])
            count = 0

        succ_F1 = np.sum(np.square(F1_shake * (MSAK_ND))) / np.sum((F1_shake * (MSAK_ND)))
        succ_F2 = np.sum(np.square(F2_shake * (MSAK_ND))) / np.sum((F2_shake * (MSAK_ND)))
        succ_F3 = np.sum(np.square(F3_shake * (MSAK_ND))) / np.sum((F3_shake * (MSAK_ND)))
       # succ_CR = np.sum(CR_shake * (MSAK_ND))/sum_MASK
       # succ_CR = np.mean(CR_shake )
        succ_CR = np.sum(np.square(CR_shake * (MSAK_ND))) / np.sum((CR_shake * (MSAK_ND)))

        limtc = c > 1
        c = 1 * (limtc) + c * (1 - limtc)

        R_N1 = np.random.rand(N_size, 1)
        F1 = (1 - c) * F1 + (c) * (succ_F1)
        R_N1 = np.random.rand(N_size, 1)
        F2 = (1 - c) * F2 + (c) * (succ_F2)
        R_N1 = np.random.rand(N_size, 1)
        F3 = (1 - c) * F3 + (c) * (succ_F3)
        R_N1 = np.random.rand(N_size, 1)
        CR = (1 - c) * CR + (c) * (succ_CR)

    else:
        succ_F1 = F1
        succ_F2 = F2
        succ_F3 = F3
        succ_CR = CR

        F1 = np.random.rand(N_size, 1)
        F2 = np.random.rand(N_size, 1)
        F3 = np.random.rand(N_size, 1)
    #  CR = np.random.rand(N_size, 1)
     #   CR = 0.5 * np.ones([N_size, 1])

    mask1 = F1 > 0.9
    mask2 = F1 < 0.1
    F1 = 0.9 * Ones_N1 * mask1 + (1 - mask1) * F1
    F1 = 0.1 * Ones_N1 * mask2 + (1 - mask2) * F1

    mask1 = F2 > 0.9
    mask2 = F2 < 0.1
    F2 = 0.9 * Ones_N1 * mask1 + (1 - mask1) * F2
    F2 = 0.1 * Ones_N1 * mask2 + (1 - mask2) * F2

    mask1 = F3 > 0.9
    mask2 = F3 < 0.1
    F3 = 0.9 * Ones_N1 * mask1 + (1 - mask1) * F3
    F3 = 0.1 * Ones_N1 * mask2 + (1 - mask2) * F3

    mask1 = CR > 0.9
    mask2 = CR < 0.1
    CR = 0.9 * Ones_N1 * mask1 + (1 - mask1) * CR
    CR = 0.1 * Ones_N1 * mask2 + (1 - mask2) * CR


def State_Estimation1():
    """Update the alternative parameter state."""
    global F1, F2, F3
    global CR
    global c
    global count
    if generation == 0:
        count = 0
    gen = 10
    count = count + 1
    add_c = Fitness_C / np.sum(Fitness_C)
    #    add_c = np.clip(add_c, 0, 2)
    c = (count - 1) / gen + add_c
    if count == gen - 1:
        c = (1) / gen * np.ones([N_size, 1])
        count = 0

    MSAK_ND = Fitness_C < pre_Fitness_C

    sum_MASK = np.sum(MSAK_ND)
    if sum_MASK != 0:

        succ_F1 = np.sum(np.square(F1_shake * (MSAK_ND))) / np.sum((F1_shake * (MSAK_ND)))
        succ_F2 = np.sum(np.square(F2_shake * (MSAK_ND))) / np.sum((F2_shake * (MSAK_ND)))
        succ_F3 = np.sum(np.square(F3_shake * (MSAK_ND))) / np.sum((F3_shake * (MSAK_ND)))
        succ_CR = np.mean(CR_shake * MSAK_ND)
        # F1 = (1 - c) * F1 + (c) * (succ_F1)
        # F2 = (1 - c) * F2 + (c) * (succ_F2)
        # F3 = (1 - c) * F3 + (c) * (succ_F3)
        # CR = (1 - c) * CR + (c) * np.mean(succ_CR)
    else:
        succ_F1 = np.random.rand(N_size, 1)
        succ_F2 = np.random.rand(N_size, 1)
        succ_F3 = np.random.rand(N_size, 1)
        succ_CR = np.random.rand(N_size, 1)

    # succ_F1 = F1_shake
    # succ_F2 = F2_shake
    # succ_F3 = F3_shake
    # succ_CR = CR_shake

    R_N1 = np.random.rand(N_size, 1)
    F1 = (1 - c) * F1 + (c) * (succ_F1)
    R_N1 = np.random.rand(N_size, 1)
    F2 = (1 - c) * F2 + (c) * (succ_F2)
    R_N1 = np.random.rand(N_size, 1)
    F3 = (1 - c) * F3 + (c) * (succ_F3)
    R_N1 = np.random.rand(N_size, 1)
    CR = (1 - c) * CR + (c) * np.mean(succ_CR)

    # R_N1 = np.random.rand(N_size, 1)
    # F1 = c * F1 + (1 - c) * succ_F1
    # R_N1 = np.random.rand(N_size, 1)
    # F2 = c * F2 + (1 - c) * succ_F2
    # R_N1 = np.random.rand(N_size, 1)
    # F3 = c * F3 + (1 - c) * succ_F3

    # F2 = (1 - c) * F2 + c * np.mean(F2)
    #  CR = (1 - c) * CR + c *(np.sum(np.square(CR)) / np.sum(CR))

    # CR = (1 - c) * CR + c * np.mean(CR_shake)

    mask1 = F1 > 0.9
    mask2 = F1 < 0.1
    F1 = 0.9 * Ones_N1 * mask1 + (1 - mask1) * F1
    F1 = 0.1 * Ones_N1 * mask2 + (1 - mask2) * F1

    mask1 = F2 > 0.9
    mask2 = F2 < 0.1
    F2 = 0.9 * Ones_N1 * mask1 + (1 - mask1) * F2
    F2 = 0.1 * Ones_N1 * mask2 + (1 - mask2) * F2

    mask1 = F3 > 0.9
    mask2 = F3 < 0.1
    F3 = 0.9 * Ones_N1 * mask1 + (1 - mask1) * F3
    F3 = 0.1 * Ones_N1 * mask2 + (1 - mask2) * F3

    mask1 = CR > 0.9
    mask2 = CR < 0.1
    CR = 0.9 * Ones_N1 * mask1 + (1 - mask1) * CR
    CR = 0.1 * Ones_N1 * mask2 + (1 - mask2) * CR


def State_Estimation1():
    """Update the alternative parameter state."""
    global F1, F2, F3
    global CR
    global c

    # MSAK_ND = pre_Fitness_C > Fitness_C
    #
    # test_c1 = 0.1 * c + 0.9 * Fitness_C / np.sum(Fitness_C)
    # test_c2 = 1 - (Fitness_C / np.sum(Fitness_C))
    # c = MSAK_ND * test_c2 + (1 - MSAK_ND) * test_c1

    c = 0.9

    mask1 = c > 1
    mask2 = c < 0.01
    c = 1 * Ones_N1 * mask1 + (1 - mask1) * c
    c = 0 * Ones_N1 * mask2 + (1 - mask2) * c

    R_N1 = np.random.rand(N_size, 1)
    c1 = (c == 0)

    F1 = c * F1 + (1 - c) * np.mean(F1_shake)
    R_N1 = np.random.rand(N_size, 1)
    F2 = c * F2 + (1 - c) * np.mean(F2_shake)
    R_N1 = np.random.rand(N_size, 1)
    F3 = c * F3 + (1 - c) * np.mean(F3_shake)

    # F2 = (1 - c) * F2 + c * np.mean(F2)
    #  CR = (1 - c) * CR + c *(np.sum(np.square(CR)) / np.sum(CR))
    R_N1 = np.random.rand(N_size, 1)
    CR = c * CR + (1 - c) * np.mean(CR_shake)
    # CR = (1 - c) * CR + c * np.mean(CR)

    mask1 = F1 > 0.9
    mask2 = F1 < 0.1
    F1 = 0.9 * Ones_N1 * mask1 + (1 - mask1) * F1
    F1 = 0.1 * Ones_N1 * mask2 + (1 - mask2) * F1

    mask1 = F2 > 0.9
    mask2 = F2 < 0.1
    F2 = 0.9 * Ones_N1 * mask1 + (1 - mask1) * F2
    F2 = 0.1 * Ones_N1 * mask2 + (1 - mask2) * F2

    mask1 = F3 > 0.9
    mask2 = F3 < 0.1
    F3 = 0.9 * Ones_N1 * mask1 + (1 - mask1) * F3
    F3 = 0.1 * Ones_N1 * mask2 + (1 - mask2) * F3

    mask1 = CR > 0.9
    mask2 = CR < 0.1
    CR = 0.9 * Ones_N1 * mask1 + (1 - mask1) * CR
    CR = 0.1 * Ones_N1 * mask2 + (1 - mask2) * CR


def main():
    """Run the configured experiments."""
    global func_num, generation
    global CR
    global Pm
    global Elite_size_rate
    global Elite_size
    global F1, F2, F3
    global PM_pro_Mat1
    global PM_pro_Mat2
    global c
    # 循环次数
    looptimes = 5
    std_diff = np.zeros([30])

    func_num = 0
    for num in range(30):
        func_num = func_num + 1
        if func_num == 2:
            continue
        print("-------------------", func_num, "-------------------", )
        # F1 = np.random.rand()
        # F2 = np.random.rand()

        for num1 in range(1):
            #   F1 = 0.1+ F1
            #  F2 = -0.1
            for num2 in range(1):
                #    F2 = 0.1 + F2
                #     Elite_size = Elite_size + int(0.1 * N_size)
                fitness_record = np.zeros(looptimes)
                for loop_count in range(looptimes):
                    # if looptimes==2:
                    #     print("!")
                    generation = 0

                    initialize()
                    evaluate()
                    keep_the_best()

                    F1 = np.random.rand(N_size, 1)
                    F2 = np.random.rand(N_size, 1)
                    F3 = np.random.rand(N_size, 1)
                   # CR = np.random.rand(N_size, 1)
                    # CR = 0.5
                    # F1 = np.ones([N_size, 1]) * 0.5
                    # F2 = np.ones([N_size, 1]) * 0.5
                    # F3 = np.ones([N_size, 1]) * 0.5
                    CR = np.ones([N_size, 1]) * 0.5
                    #  c = 0.9

                    PM_pro_Mat1 = F1 * np.ones([N_size, DVARS])
                    PM_pro_Mat2 = F2 * np.ones([N_size, DVARS])

                    get_elite_pop()
                    #State_Estimation()
                    while generation < generation1:
                        # if generation != 0:

                        Mutation_new()
                        Crossover()
                        evaluate_U_X_pop()

                        Selection()

                        keep_the_best()
                        State_Estimation()

                        Elite_size_rate =int((1-(generation/generation1))/2+1)
                        Elite_size = int(N_size * Elite_size_rate)

                        get_elite_pop()
                        # get_elite_pop()
                        # State_Estimation()

                        generation = generation + 1
                        # if generation % 100  == 0:
                        #     print(generation, g_best_Fitness[0] - func_num * 100)
                    fitness_record[loop_count] = g_best_Fitness - func_num * 100
                    print(fitness_record[loop_count])
                max_data = np.max(fitness_record)
                min_data = np.min(fitness_record)
                avg_data = (np.sum(fitness_record) - max_data - min_data) / (looptimes - 2)
                # 输出looptimes次迭代的平均值
                #   print(F1, F2, avg_data)
              #  std_diff[func_num-1] = np.std(fitness_record)
                print(avg_data)

                # 获取当前的时间戳
                timestamp = datetime.datetime.now().strftime('%Y%m%d%H%M%S')
                filenames =str(DVARS)+str('_')+ str(func_num) + str('_DMDE_') + str(timestamp)
                # 创建文件路径
                file_path = os.path.join('RMDE_test_data_20240731', f'{filenames}.txt')
                # 确保目录存在
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                # 创建并写入文件
                with open(file_path, 'w') as f:
                  #  f.write(str(fitness_record) + '\n')
                    for item in fitness_record:
                        f.write(str(item) + '\n')
                    f.write('min_fitness: ' + str(np.min(fitness_record)) + '\n')
                    f.write('max_fitness: ' + str(np.max(fitness_record)) + '\n')
                   # f.write('mean_fitness: ' + str(np.mean(fitness_record)) + '\n')
                    max_data = np.max(fitness_record)
                    min_data = np.min(fitness_record)
                    avg_data = (np.sum(fitness_record) - max_data - min_data) / (looptimes - 2)
                    f.write('avg_data: ' + str(avg_data) + '\n')
                    print("avg_data:",avg_data)
                    std_diff= np.std(fitness_record)
                    print("std_diff:", std_diff)
                    f.write('std_diff: ' + str(std_diff) + '\n')


if __name__ == '__main__':
    main()
