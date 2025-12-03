import copy
import math
from datetime import time

import numpy
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import random

from Hapi.rrm.wrapper import Wrapper


class Calibration(Catchment):
    """Calibration.

    Calibration class contains to connect the parameter spatial distribution
    function with the with both component of the spatial representation of the
    hydrological process (conceptual model & spatial routing) to calculate the
    performance of predicted runoff at known locations based on given
    performance function
    Calibration类包含将参数空间分布函数与水文过程的空间表示（概念模型和空间路由）的两个组成部分连接起来，根据给定的性能函数在已知位置计算预测径流的性能

    The calibration class is sub-class from the Catchment super class so you
    need to create the Catchment object first to be able to run the calibration
    Calibration类是Catchment超类的子类，因此您需要先创建Catchment对象才能运行校准
    """

    def __init__(
            self,
            name: Any,
            start: str,
            end: str,
            fmt: str = "%Y-%m-%d",
            SpatialResolution: Optional[str] = "Lumped",
            TemporalResolution: Optional[str] = "Daily",
            RouteRiver: Optional[str] = "Muskingum",
    ):
        """Calibration.

        to instantiate the Calibration object you need to provide the following
        arguments

        Parameters
        ----------
        name : [str]
            Name of the Catchment.
        start : [str]
            starting date.
        end : [str]
            end date.
        fmt : [str], optional
            format of the given date. The default is "%Y-%m-%d".
        SpatialResolution : [str], optional
            Lumped or 'Distributed' . The default is 'Lumped'.
        TemporalResolution : [str], optional
            "Hourly" or "Daily". The default is "Daily".

        Returns
        -------
        None.
        """
        self.name = name
        self.start = dt.datetime.strptime(start, fmt)
        self.end = dt.datetime.strptime(end, fmt)
        self.SpatialResolution = SpatialResolution
        self.TemporalResolution = TemporalResolution

        conversionfactor = (1000 * 24 * 60 * 60) / (1000 ** 2)

        if TemporalResolution.lower() == "daily":
            self.dt = 1  # 24
            self.conversionfactor = conversionfactor * 1
            self.Index = pd.date_range(self.start, self.end, freq="D")
        elif TemporalResolution.lower() == "hourly":
            self.dt = 1  # 24
            self.conversionfactor = conversionfactor * 1 / 24
            self.Index = pd.date_range(self.start, self.end, freq="H")
        else:
            # TODO calculate the teporal resolution factor
            # q mm , area sq km  (1000**2)/1000/f/60/60 = 1/(3.6*f)
            # if daily tfac=24 if hourly tfac=1 if 15 min tfac=0.25
            self.Tfactor = 24

        self.RouteRiver = RouteRiver
        self.RouteRiver = RouteRiver
        self.Parameters = None
        self.data = None
        self.Prec = None
        self.TS = None
        self.Temp = None
        self.ET = None
        self.ll_temp = None
        self.QGauges = None
        self.Snow = None
        self.Maxbas = None
        self.LumpedModel = None
        self.CatArea = None
        self.InitialCond = None
        self.q_init = None
        self.GaugesTable = None
        self.UB = None
        self.LB = None
        self.cols = None
        self.rows = None
        self.NoDataValue = None
        self.FlowAccArr = None
        self.no_elem = None
        self.acc_val = None
        self.Outlet = None
        self.CellSize = None
        self.px_area = None
        self.px_tot_area = None
        self.FlowDirArr = None
        self.FDT = None
        self.FPLArr = None
        (
            self.DEM,
            self.BankfullDepth,
            self.RiverWidth,
            self.RiverRoughness,
            self.FloodPlainRoughness,
        ) = (None, None, None, None, None)
        self.qout, self.Qtot = None, None
        self.quz_routed, self.qlz_translated, self.statevariables = None, None, None
        self.anim = None
        self.quz, self.qlz = None, None
        self.Qsim = None
        self.Qsim_uz = None
        self.Qsim_lz = None
        self.Metrics = None

        pass

    def runCalibration_MACA_HMC_2(self, SpatialVarFun, OptimizationArgs, printError=None):
        # 评估输入数据维度是否正确
        [fd_rows, fd_cols] = self.FlowDirArr.shape
        assert (
                fd_rows == self.rows and fd_cols == self.cols
        ), "all input data should have the same number of rows"
        assert (
                np.shape(self.Prec)[0] == self.rows
                and np.shape(self.ET)[0] == self.rows
                and np.shape(self.Temp)[0] == self.rows
        ), "all input data should have the same number of rows"
        assert (
                np.shape(self.Prec)[1] == self.cols
                and np.shape(self.ET)[1] == self.cols
                and np.shape(self.Temp)[1] == self.cols
        ), "all input data should have the same number of columns"
        assert (
                np.shape(self.Prec)[2] == np.shape(self.ET)[2] and np.shape(self.Temp)[2]
        ), "all meteorological input data should have the same length"

        # 获取参数
        sizepop = OptimizationArgs[0]  # 种群大小
        maxgen = OptimizationArgs[1]  # 迭代次数
        pcross = OptimizationArgs[2]  # 交叉概率
        pmutation = OptimizationArgs[3]  # 变异概率
        MuskingumK_pos = OptimizationArgs[4]  # 马斯京跟法参数K所在位置
        lenchrom = SpatialVarFun.ParametersNO  # 染色体长度
        par_result_path = OptimizationArgs[5]
        start_time = OptimizationArgs[6]
        xname = OptimizationArgs[7]
        save_indices = OptimizationArgs[8]
        ALG = OptimizationArgs[9]
        N = OptimizationArgs[10]
        history = np.zeros((maxgen + 1, 6))
        history[0] = N

        print("MACA-HMC Calibration starts")

        # 计算目标函数
        def func(par):
            SpatialVarFun.Function(par)
            self.Parameters = SpatialVarFun.Par3d
            # 运行模型
            Wrapper.RRMModel(self)
            # 计算模型表现
            error = self.OF(self.QGauges, *[self.GaugesTable])

            # 打印误差值
            if printError != 0:
                print(round(error, 3))

            return error

        # 生成初始种群
        def code(lenchrom, lb, ub, MuskingumK_pos):
            a = [np.random.rand() for _ in range(lenchrom)]  # 在0-1之间生成随机数，包含 lenchrom 个元素
            flag = 0

            # 如果生成的 a 中第一个元素等于 0，重新生成，直到第一个元素不等于 0 为止
            while a[0] == 0:
                a = [np.random.rand() for _ in range(lenchrom)]

            # 进入主循环，直到 flag 不等于 0 为止
            while flag == 0:
                for j in range(lenchrom - 1):
                    a[j + 1] = 4 * a[j] * (1 - a[j])  # 混沌序列的生成（logistic映射）
                pick = a  # 将生成的混沌序列赋值给 pick
                ret = lb + (ub - lb) * pick  # 混沌线性插值，生成染色体
                # 判断K所在位置
                f = list(range(MuskingumK_pos, lenchrom, SpatialVarFun.no_parameters))
                # 修改K值上下限
                for i in range(len(f)):
                    index = MuskingumK_pos + i * SpatialVarFun.no_parameters
                    lower_bound = 1 / (2 * (1 - ret[index + 1]))  # 计算下界，index + 1为x的位置
                    upper_bound = 1 / (2 * ret[index + 1])  # 计算上界
                    lb[index] = lower_bound
                    ub[index] = upper_bound
                # 根据K修正后的边界再次混沌插值
                ret = lb + (ub - lb) * pick  # 混沌线性插值，生成染色体
                flag = con(lenchrom, lb, ub, ret, MuskingumK_pos)  # 检验染色体的可行性

            return ret

        def code1(lenchrom, lb, ub, chrom, MuskingumK_pos):
            a = [2 * np.random.rand() - 1 for _ in range(lenchrom)]  # 在-1-1之间生成随机数，包含 lenchrom 个元素
            flag = 0

            # 如果生成的 a 中第一个元素等于 0，重新生成，直到第一个元素不等于 0 为止
            while a[0] == 0:
                a = [np.random.rand() for _ in range(lenchrom)]

            # 进入主循环，直到 flag 不等于 0为止
            while flag == 0:
                for j in range(lenchrom - 1):
                    a[j + 1] = 4 * a[j] * (1 - abs(a[j]))  # 混沌序列的生成（logistic映射）
                pick = np.array(a) * 0.1
                c1 = chrom - lb
                c2 = ub - chrom
                for i in range(lenchrom):
                    if c1[i] < c2[i]:
                        chrom[i] = chrom[i] + c1[i] * pick[i]  # 混沌线性插值
                    else:
                        chrom[i] = chrom[i] + c2[i] * pick[i]
                # 判断ret0是否超出边界
                for i in range(lenchrom):
                    if chrom[i] > ub[i]:
                        chrom[i] = lb[i] + (ub[i] - lb[i]) * 0.99
                    elif chrom[i] < lb[i]:
                        chrom[i] = lb[i] + (ub[i] - lb[i]) * 0.01
                # 判断K所在位置
                f = list(range(MuskingumK_pos, lenchrom, SpatialVarFun.no_parameters))
                # 修改K值上下限
                for i in range(len(f)):
                    index = MuskingumK_pos + i * SpatialVarFun.no_parameters
                    lb[index] = 1 / (2 * (1 - chrom[index + 1]))  # 计算下界，index + 1为x的位置
                    ub[index] = 1 / (2 * chrom[index + 1])  # 计算上界
                    if pick[index] > 0:
                        chrom[index] = lb[index] + (ub[index] - lb[index]) * pick[index]
                    else:
                        chrom[index] = ub[index] + (ub[index] - lb[index]) * pick[index]

                ret = chrom  # 将混沌插值后的染色体赋值给 ret
                flag = con(lenchrom, lb, ub, ret, MuskingumK_pos)  # 检验染色体的可行性

            return ret

        def code2(lenchrom, lb, ub, chrom1, MuskingumK_pos):
            # b = chrom1.shape[1]     # 染色体长度
            flag = 0

            # 进入主循环，直到 flag 不等于 0 为止
            while flag == 0:
                for i in range(lenchrom):
                    # 如果染色体中的变量超过上边界，则将其调整为区间范围值的 0.95 倍
                    if chrom1[i] > ub[i]:
                        chrom1[i] = lb[i] + 0.95 * (ub[i] - lb[i])
                    # 如果染色体中的变量超过下边界，则将其调整为区间范围值的 0.05 倍
                    elif chrom1[i] < lb[i]:
                        chrom1[i] = lb[i] + 0.05 * (ub[i] - lb[i])
                # 判断K所在位置
                f = list(range(MuskingumK_pos, lenchrom, SpatialVarFun.no_parameters))
                # 修改K值
                for i in range(len(f)):
                    index = MuskingumK_pos + i * SpatialVarFun.no_parameters
                    lb[index] = 1 / (2 * (1 - chrom1[index + 1]))
                    ub[index] = 1 / (2 * chrom1[index + 1])
                    if chrom1[index] > ub[index]:
                        chrom1[index] = lb[index] + 0.95 * (ub[index] - lb[index])
                    elif chrom1[index] < lb[index]:
                        chrom1[index] = lb[index] + 0.05 * (ub[index] - lb[index])
                ret = chrom1

                flag = con(lenchrom, lb, ub, ret, MuskingumK_pos)  # 检验染色体的可行性

            return ret

        # 检验染色体是否可行（约束）
        def con(lenchrom, lb, ub, ret, MuskingumK_pos):
            flag = 1
            # 判断所有参数是否在边界内
            for i in range(lenchrom):
                if ret[i] < lb[i] or ret[i] > ub[i]:
                    # print(i)
                    flag = 0
                    return flag

            # 计算参数K所在的位置
            f = list(range(MuskingumK_pos, lenchrom, SpatialVarFun.no_parameters))
            # 判断参数K是否满足约束
            for i in range(len(f)):
                index = MuskingumK_pos + i * SpatialVarFun.no_parameters
                if len(ret) > index:
                    lower_bound = 1 / (2 * (1 - ret[index + 1]))  # 计算下界，index + 1为x的位置
                    upper_bound = 1 / (2 * ret[index + 1])  # 计算上界
                    if ret[index] <= lower_bound or ret[index] >= upper_bound:
                        flag = 0
                        return flag  # 如果K值不满足约束，直接返回
            return flag

        def select(individuals, sizepop):
            individuals_select = individuals.copy()
            individuals_select['fitness'] = 1. / individuals['fitness']  # 将适应度函数取倒数
            sumfitness = np.sum(individuals_select['fitness'])
            sumf = individuals_select['fitness'] / sumfitness  # 计算每个染色体被选择的概率（适应度越大，倒数越小，占比越小，选择的概率越小）
            index = []

            for i in range(sizepop):  # 转sizepop次轮盘
                pick = np.random.rand()

                while pick == 0:
                    pick = np.random.rand()

                for j in range(sizepop):
                    pick = pick - sumf[j]

                    if pick < 0:
                        index.append(j)
                        break  # 寻找落入的区间，此次转轮盘选中了染色体i，注意：在转sizepop次轮盘的过程中，有可能会重复选择某些染色体

            individuals['chrom'] = individuals['chrom'][index, :]
            individuals['fitness'] = individuals['fitness'][index]

            print(f"选择染色体个数", len(individuals['chrom']))

            return individuals

        # 交叉
        def cross(pcross, lenchrom, chrom, sizepop, lb_cross, ub_cross, MuskingumK_pos):
            for i in range(sizepop):
                # 随机选择两个染色体进行交叉
                pick = np.random.rand(2)  # 随机生成1行2列的矩阵
                while np.prod(pick) == 0:  # 计算随机生成的1行2列的矩阵中两个元素的乘积
                    pick = np.random.rand(2)
                index = np.ceil(pick * sizepop - 1).astype(int)  # ceil函数为取整函数（向上取整）

                # 交叉概率决定是否进行交叉
                pick = np.random.rand()
                while pick == 0:
                    pick = np.random.rand()
                if pick < pcross:
                    flag = 0
                    # 随机选择交叉位置
                    pick = np.random.rand()
                    while pick == 0:
                        pick = np.random.rand()
                    pos = np.ceil(pick * lenchrom - 1).astype(int)
                    # 随机选择进行交叉的位置，即选择第几个变量进行交叉，注意：两个染色体交叉的位置相同
                    # 交叉开始
                    for k in range(pos, lenchrom):
                        temp = chrom[index[0], k]
                        chrom[index[0], k] = chrom[index[1], k]
                        chrom[index[1], k] = temp

                    while flag == 0:
                        flag1 = con(lenchrom, lb_cross, ub_cross, chrom[index[0], :], MuskingumK_pos)  # 检验染色体1的可行性
                        flag2 = con(lenchrom, lb_cross, ub_cross, chrom[index[1], :], MuskingumK_pos)  # 检验染色体2的可行性
                        if flag1 * flag2 == 0:
                            flag = 0
                            # 纠正,将不可行的染色体变为可行,将超出边界的变量变为边界值
                            for j in range(2):
                                a = chrom[index[j], :].copy()
                                # 修正k的上下边界
                                lb_temp = lb_cross.copy()
                                ub_temp = ub_cross.copy()
                                f = list(range(MuskingumK_pos, lenchrom, SpatialVarFun.no_parameters))
                                for i in range(len(f)):
                                    index1 = MuskingumK_pos + i * SpatialVarFun.no_parameters
                                    lb_temp[index1] = 1 / (2 * (1 - a[index1 + 1]))
                                    ub_temp[index1] = 1 / (2 * a[index1 + 1])
                                    if a[index1] > ub_temp[index1]:
                                        a[index1] = lb_temp[index1] + (ub_temp[index1] - lb_temp[index1]) * 0.99
                                    elif a[index1] < lb_temp[index1]:
                                        a[index1] = lb_temp[index1] + (ub_temp[index1] - lb_temp[index1]) * 0.01
                                # 修正参数
                                b = lb_temp
                                c = ub_temp
                                a[a < b] = b[a < b]
                                a[a > c] = c[a > c]
                                chrom[index[j], :] = a
                        else:
                            flag = 1  # 如果两个染色体都可行，则退出循环，表示交叉成功
            ret = chrom
            print(f"交叉染色体基因个数：", len(ret))
            return ret

        # 变异
        def mutation(pmutation, lenchrom, chrom, sizepop, pop, lb, ub, MuskingumK_pos):
            for i in range(sizepop):
                pick = np.random.rand()  # 随机选择一个染色体进行变异
                while pick == 0:
                    pick = np.random.rand()

                index = np.ceil(pick * sizepop - 1).astype(int)  # ceil函数为取整函数（向上取整）

                # 变异概率决定该轮循环是否进行变异
                pick = np.random.rand()
                if pick < pmutation:
                    flag = 0
                    while flag == 0:
                        # 变异位置
                        pick = np.random.rand()
                        while pick == 0:
                            pick = np.random.rand()

                        pos = np.ceil(pick * lenchrom - 1).astype(int)  # 随机选择了染色体变异的位置，即选择了第pos个变量进行变异
                        v = chrom[index, pos]
                        v1 = v - lb[pos]
                        v2 = ub[pos] - v

                        pick = np.random.rand()  # 变异开始
                        if pick > 0.5:
                            delta = v2 * (1 - pick ** ((1 - pop[0] / pop[1]) ** 2))
                            chrom[index, pos] = v + delta
                        else:
                            delta = v1 * (1 - pick ** ((1 - pop[0] / pop[1]) ** 2))
                            chrom[index, pos] = v - delta

                        # 判断是否参数f发生变异，若发生变异进一步判断K是否满足约束
                        f = list(range(MuskingumK_pos, lenchrom, SpatialVarFun.no_parameters))  # 计算参数K所在的位置
                        if pos - 1 in f:
                            for i in range(len(f)):
                                index1 = MuskingumK_pos + i * SpatialVarFun.no_parameters
                                lb[index1] = 1 / (2 * (1 - chrom[index, index1 + 1]))
                                ub[index1] = 1 / (2 * chrom[index, index1 + 1])
                                if chrom[index, index1] > ub[index1]:
                                    chrom[index, index1] = lb[index1] + (ub[index1] - lb[index1]) * 0.99
                                elif chrom[index, index1] < lb[index1]:
                                    chrom[index, index1] = lb[index1] + (ub[index1] - lb[index1]) * 0.01

                        flag = con(lenchrom, lb, ub, chrom[index, :], MuskingumK_pos)  # 检验染色体的可行性

            ret = chrom
            print(f"变异染色体基因个数：", len(ret))
            return ret

        individuals = {'fitness': np.zeros(sizepop), 'chrom': np.zeros((sizepop, lenchrom)), 'Itot': np.zeros(sizepop)}
        individuals1 = {'fitness': np.zeros(10), 'chrom': np.zeros((10, lenchrom)), 'Itot': np.zeros(10)}
        individuals2 = {'fitness': np.zeros(20), 'chrom': np.zeros((20, lenchrom)), 'Itot': np.zeros(20)}
        trace_all = []  # 记录所有产生的适应度和染色体
        lb = self.LB.copy()
        ub = self.UB.copy()

        # 计算适应度
        for j in range(sizepop):
            individuals['chrom'][j, :] = code(lenchrom, lb, ub, MuskingumK_pos)
            par = individuals['chrom'][j, :]
            individuals['fitness'][j] = func(par)

        # 找到最小适应度的染色体及它们在种群中的位置
        bestfitness, bestindex = np.min(individuals['fitness']), np.argmin(individuals['fitness'])
        bestchrom = individuals['chrom'][bestindex, :]
        avgfitness = np.sum(individuals['fitness']) / sizepop

        # 记录所有适应度和染色体
        trace_all.extend([individuals['fitness'], individuals['chrom']])

        print('初始种群的最优适应度为：', bestfitness)

        # 初始化pbest和gbest (用于全局PSO)
        pbest_x = np.copy(individuals['chrom'])
        pbest_fitness = np.copy(individuals['fitness'])
        gbest_x = np.copy(bestchrom)
        gbest_fitness = np.copy(bestfitness)

        # 初始化PSO速度
        n_dim = SpatialVarFun.ParametersNO
        LB = self.LB.copy()
        UB = self.UB.copy()
        lb_pso, ub_pso = np.array(LB) * np.ones(n_dim), np.array(UB) * np.ones(n_dim)
        v_high = ub_pso - lb_pso
        dV_global = np.random.uniform(low=-v_high, high=v_high, size=(sizepop, n_dim))

        # 进化开始
        trace = []  # 记录每一代的最优适应度和平均适应度
        time_trace = []  # 记录每一代耗时
        par_trace = []  # 记录每一代的最优参数
        lg1 = 0  # 控制混沌操作的参数
        lg1trace = []  # 记录混沌操作的轮次

        for i in range(maxgen):
            # 在每一代循环开始时，初始化一个空的 individuals_new
            individuals_new = {'fitness': np.array([]), 'chrom': np.array([]), 'Itot': np.array([])}
            N = history[i]

            # ==================== CPSGA算法 ====================
            Nr_CPSGA = [ii for ii, alg in enumerate(ALG) if alg == 'CPSGA']
            Nc = len(Nr_CPSGA)
            for qq in range(Nc):
                print('开始第', i + 1, '次CPSGA操作')
                NrPoints = int(N[Nr_CPSGA[qq]])

                # ✅ 基于全部父代进行选择、交叉、变异（仍在sizepop规模上操作）
                individuals_cpsga = copy.deepcopy(select(individuals, sizepop))

                lb = self.LB.copy()
                ub = self.UB.copy()
                individuals_cpsga['chrom'] = cross(pcross, lenchrom, individuals_cpsga['chrom'], sizepop, lb, ub,
                                                   MuskingumK_pos)
                lb = self.LB.copy()
                ub = self.UB.copy()
                individuals_cpsga['chrom'] = mutation(pmutation, lenchrom, individuals_cpsga['chrom'], sizepop,
                                                      [i, maxgen], lb, ub, MuskingumK_pos)

                # ✅ 筛选出NrPoints个个体进行后续操作（随机筛选或基于多样性）
                # 方案1: 随机筛选
                selected_indices = np.random.choice(sizepop, NrPoints, replace=False)

                # 方案2: 均匀筛选（保持多样性）
                # selected_indices = np.linspace(0, sizepop-1, NrPoints, dtype=int)

                # 方案3: 基于约束条件筛选（优先选择满足约束的）
                # 这里我们用随机筛选

                # ✅ 只保留筛选出的NrPoints个个体
                individuals_cpsga_selected = {
                    'fitness': np.zeros(NrPoints),
                    'chrom': individuals_cpsga['chrom'][selected_indices, :].copy(),
                    'Itot': np.zeros(NrPoints)
                }

                # ✅ 只对NrPoints个个体计算适应度（节省计算）
                for j1 in range(NrPoints):
                    par = individuals_cpsga_selected['chrom'][j1, :]
                    individuals_cpsga_selected['fitness'][j1] = func(par)

                # 找到最小适应度
                newbestfitness, newbestindex = np.min(individuals_cpsga_selected['fitness']), np.argmin(
                    individuals_cpsga_selected['fitness'])

                if bestfitness > newbestfitness:
                    bestfitness = newbestfitness
                    bestindex = newbestindex
                    bestchrom = individuals_cpsga_selected['chrom'][bestindex, :]

                print('第', i, '次CPSGA交叉变异最优适应度为：', bestfitness)

                trace_all[0] = np.concatenate([trace_all[0], individuals_cpsga_selected['fitness']])
                trace_all[1] = np.concatenate([trace_all[1], individuals_cpsga_selected['chrom']])

                # ✅ 下面的精英个体混沌操作和较劣个体扰动操作在NrPoints规模上进行
                n1 = min(10, max(2, NrPoints // 5))  # 精英个体数量
                n2 = min(20, max(3, NrPoints // 2))  # 较劣个体数量

                individuals1_cpsga = {'fitness': np.zeros(n1), 'chrom': np.zeros((n1, lenchrom)), 'Itot': np.zeros(n1)}
                individuals2_cpsga = {'fitness': np.zeros(n2), 'chrom': np.zeros((n2, lenchrom)), 'Itot': np.zeros(n2)}

                # 根据适应度进行排序
                b = np.argsort(individuals_cpsga_selected['fitness'])  # 从小到大
                b1 = np.argsort(individuals_cpsga_selected['fitness'], kind='mergesort')[::-1]  # 从大到小
                print("排序结束")

                # 划分点集1（精英个体）
                individuals1_cpsga['fitness'] = individuals_cpsga_selected['fitness'][b[:n1]].copy()
                individuals1_cpsga['chrom'] = individuals_cpsga_selected['chrom'][b[:n1], :].copy()
                print(f"划分点集1结束，individual1染色体个数：", len(individuals1_cpsga['chrom']))

                # 划分点集2（较劣个体）
                individuals2_cpsga['fitness'] = individuals_cpsga_selected['fitness'][b1[:n2]].copy()
                individuals2_cpsga['chrom'] = individuals_cpsga_selected['chrom'][b1[:n2], :].copy()
                print(f"划分点集2结束,individual2染色体个数：", len(individuals2_cpsga['chrom']))

                # 精英个体混沌操作
                for p in range(n1):
                    lb = self.LB.copy()
                    ub = self.UB.copy()
                    individuals1_cpsga['chrom'][p, :] = code1(lenchrom, lb, ub, individuals1_cpsga['chrom'][p, :],
                                                              MuskingumK_pos)

                individuals_cpsga_selected['chrom'][b[:n1], :] = individuals1_cpsga['chrom']
                print("精英个体混沌操作结束")

                # 较劣个体扰动操作(PSO)
                if (i - lg1) >= 50:
                    if len(trace) > 11 and (trace[-1][0] - trace[-11][0]) < 0:
                        for j in range(n2):
                            lb = self.LB.copy()
                            ub = self.UB.copy()
                            individuals2_cpsga['chrom'][j, :] = code(lenchrom, lb, ub, MuskingumK_pos)
                            par = individuals2_cpsga['chrom'][j, :]
                            individuals2_cpsga['fitness'][j] = func(par)
                        lg1 = i
                        lg1trace.append(lg1)
                    else:
                        best_second = individuals_cpsga_selected['chrom'][b[min(1, len(b) - 1)], :]
                        v1 = 2 * np.random.rand(n2, lenchrom) * (best_second - individuals2_cpsga['chrom'][:n2, :]) + \
                             2 * np.random.rand(n2, lenchrom) * (bestchrom - individuals2_cpsga['chrom'][:n2, :])
                        individuals2_cpsga['chrom'][:n2, :] = individuals2_cpsga['chrom'][:n2, :] + v1
                        for p1 in range(n2):
                            lb = self.LB.copy()
                            ub = self.UB.copy()
                            individuals2_cpsga['chrom'][p1, :] = code2(lenchrom, lb, ub,
                                                                       individuals2_cpsga['chrom'][p1, :],
                                                                       MuskingumK_pos)
                        individuals_cpsga_selected['chrom'][b1[:n2], :] = individuals2_cpsga['chrom']
                else:
                    best_second = individuals_cpsga_selected['chrom'][b[min(1, len(b) - 1)], :]
                    v1 = 2 * np.random.rand(n2, lenchrom) * (best_second - individuals2_cpsga['chrom'][:n2, :]) + \
                         2 * np.random.rand(n2, lenchrom) * (bestchrom - individuals2_cpsga['chrom'][:n2, :])
                    individuals2_cpsga['chrom'][:n2, :] = individuals2_cpsga['chrom'][:n2, :] + v1
                    for p1 in range(n2):
                        lb = self.LB.copy()
                        ub = self.UB.copy()
                        individuals2_cpsga['chrom'][p1, :] = code2(lenchrom, lb, ub, individuals2_cpsga['chrom'][p1, :],
                                                                   MuskingumK_pos)
                    individuals_cpsga_selected['chrom'][b1[:n2], :] = individuals2_cpsga['chrom']
                print("较劣个体扰动操作结束")

                # 重新计算适应度
                for j in range(NrPoints):
                    par = individuals_cpsga_selected['chrom'][j, :]
                    individuals_cpsga_selected['fitness'][j] = func(par)

                newbestfitness, newbestindex = np.min(individuals_cpsga_selected['fitness']), np.argmin(
                    individuals_cpsga_selected['fitness'])

                if bestfitness > newbestfitness:
                    bestfitness = newbestfitness
                    bestindex = newbestindex
                    bestchrom = individuals_cpsga_selected['chrom'][bestindex, :]

                trace_all[0] = np.concatenate([trace_all[0], individuals_cpsga_selected['fitness']])
                trace_all[1] = np.concatenate([trace_all[1], individuals_cpsga_selected['chrom']])

                bestindex = np.argmin(trace_all[0])
                bestfitness = trace_all[0][bestindex]
                bestchrom = trace_all[1][bestindex]
                print('第', i + 1, '次CPSGA精英个体混沌操作最优适应度为：', bestfitness)

                # ✅ 直接使用NrPoints个子代
                CPSGA_fitness = individuals_cpsga_selected['fitness']
                CPSGA_chrom = individuals_cpsga_selected['chrom']
                CPSGA_Itot = np.full(NrPoints, Nr_CPSGA[qq] + 1)

            # ==================== DE算法 ====================
            Nr_DE = [ii for ii, alg in enumerate(ALG) if alg == 'DE']
            Nc = len(Nr_DE)
            for qq in range(Nc):
                print('开始第', i + 1, '次DE操作')
                NrPoints = int(N[Nr_DE[qq]])

                # ✅ 基于全部父代进行DE操作
                individuals_de = copy.deepcopy(individuals)

                X = copy.deepcopy(individuals_de['chrom'])
                random_idx = np.random.randint(0, sizepop, size=(sizepop, 3))
                r1, r2, r3 = random_idx[:, 0], random_idx[:, 1], random_idx[:, 2]

                F = 0.5
                V = X[r1, :] + F * (X[r2, :] - X[r3, :])

                n_dim = SpatialVarFun.ParametersNO
                LB = self.LB.copy()
                UB = self.UB.copy()
                lb_de, ub_de = np.array(LB) * np.ones(n_dim), np.array(UB) * np.ones(n_dim)
                mask = np.random.uniform(low=lb_de, high=ub_de, size=(sizepop, n_dim))
                V = np.where(V < lb_de, mask, V)
                V = np.where(V > ub_de, mask, V)

                # K参数约束检查
                f = list(range(MuskingumK_pos, lenchrom, SpatialVarFun.no_parameters))
                for index in range(sizepop):
                    flag = 0
                    while flag == 0:
                        local_lb = lb_de.copy()
                        local_ub = ub_de.copy()
                        for ii in range(len(f)):
                            index1 = MuskingumK_pos + ii * SpatialVarFun.no_parameters
                            local_lb[index1] = 1 / (2 * (1 - V[index, index1 + 1]))
                            local_ub[index1] = 1 / (2 * V[index, index1 + 1])
                            if V[index, index1] > local_ub[index1]:
                                V[index, index1] = local_lb[index1] + (local_ub[index1] - local_lb[index1]) * 0.99
                            elif V[index, index1] < local_lb[index1]:
                                V[index, index1] = local_lb[index1] + (local_ub[index1] - local_lb[index1]) * 0.01

                        flag = con(lenchrom, local_lb, local_ub, V[index, :], MuskingumK_pos)

                # ✅ 随机筛选NrPoints个个体（而不是基于适应度）
                selected_indices = np.random.choice(sizepop, NrPoints, replace=False)

                # ✅ 创建筛选后的种群结构
                individuals_de_selected = {
                    'fitness': np.zeros(NrPoints),
                    'chrom': V[selected_indices, :].copy(),
                    'Itot': np.zeros(NrPoints)
                }

                # ✅ 只对NrPoints个个体计算适应度
                for j in range(NrPoints):
                    par = individuals_de_selected['chrom'][j, :]
                    individuals_de_selected['fitness'][j] = func(par)

                # 找到最小适应度
                newbestfitness, newbestindex = np.min(individuals_de_selected['fitness']), np.argmin(
                    individuals_de_selected['fitness'])

                if bestfitness > newbestfitness:
                    bestfitness = newbestfitness
                    bestindex = newbestindex
                    bestchrom = individuals_de_selected['chrom'][bestindex, :]

                trace_all[0] = np.concatenate([trace_all[0], individuals_de_selected['fitness']])
                trace_all[1] = np.concatenate([trace_all[1], individuals_de_selected['chrom']])

                bestindex = np.argmin(trace_all[0])
                bestfitness = trace_all[0][bestindex]
                bestchrom = trace_all[1][bestindex]
                print('第', i + 1, '次DE操作最优适应度为：', bestfitness)

                # ✅ 直接使用NrPoints个子代
                DE_fitness = individuals_de_selected['fitness']
                DE_chrom = individuals_de_selected['chrom']
                DE_Itot = np.full(NrPoints, Nr_DE[qq] + 1)

            # ==================== GA算法 ====================
            Nr_GA = [ii for ii, alg in enumerate(ALG) if alg == 'GA']
            Nc = len(Nr_GA)
            for qq in range(Nc):
                print('开始第', i + 1, '次GA操作')
                NrPoints = int(N[Nr_GA[qq]])

                # ✅ 基于全部父代进行选择、交叉、变异
                individuals_ga = copy.deepcopy(select(individuals, sizepop))

                lb = self.LB.copy()
                ub = self.UB.copy()
                individuals_ga['chrom'] = cross(pcross, lenchrom, individuals_ga['chrom'], sizepop, lb, ub,
                                                MuskingumK_pos)
                lb = self.LB.copy()
                ub = self.UB.copy()
                individuals_ga['chrom'] = mutation(pmutation, lenchrom, individuals_ga['chrom'], sizepop, [i, maxgen],
                                                   lb, ub, MuskingumK_pos)

                # ✅ 随机筛选NrPoints个个体
                selected_indices = np.random.choice(sizepop, NrPoints, replace=False)

                # ✅ 创建筛选后的种群结构
                individuals_ga_selected = {
                    'fitness': np.zeros(NrPoints),
                    'chrom': individuals_ga['chrom'][selected_indices, :].copy(),
                    'Itot': np.zeros(NrPoints)
                }

                # ✅ 只对NrPoints个个体计算适应度
                for j1 in range(NrPoints):
                    par = individuals_ga_selected['chrom'][j1, :]
                    individuals_ga_selected['fitness'][j1] = func(par)

                # 找到最小适应度
                newbestfitness, newbestindex = np.min(individuals_ga_selected['fitness']), np.argmin(
                    individuals_ga_selected['fitness'])

                if bestfitness > newbestfitness:
                    bestfitness = newbestfitness
                    bestindex = newbestindex
                    bestchrom = individuals_ga_selected['chrom'][bestindex, :]

                trace_all[0] = np.concatenate([trace_all[0], individuals_ga_selected['fitness']])
                trace_all[1] = np.concatenate([trace_all[1], individuals_ga_selected['chrom']])

                bestindex = np.argmin(trace_all[0])
                bestfitness = trace_all[0][bestindex]
                bestchrom = trace_all[1][bestindex]
                print('第', i + 1, '次GA操作最优适应度为：', bestfitness)

                # ✅ 直接使用NrPoints个子代
                GA_fitness = individuals_ga_selected['fitness']
                GA_chrom = individuals_ga_selected['chrom']
                GA_Itot = np.full(NrPoints, Nr_GA[qq] + 1)

            # ==================== PSO算法 ====================
            Nr_PSO = [ii for ii, alg in enumerate(ALG) if alg == 'PSO']
            Nc = len(Nr_PSO)
            for qq in range(Nc):
                print('开始第', i + 1, '次PSO操作')
                NrPoints = int(N[Nr_PSO[qq]])

                # ✅ 基于全部父代进行PSO操作
                individuals_pso = copy.deepcopy(individuals)
                X_PSO = individuals_pso['chrom'].copy()
                current_fitness = individuals_pso['fitness'].copy()

                # ✅ 更新个体最优（pbest）
                for j in range(sizepop):
                    if current_fitness[j] < pbest_fitness[j]:
                        pbest_x[j] = np.copy(X_PSO[j])
                        pbest_fitness[j] = current_fitness[j]

                # ✅ 更新全局最优（gbest）
                best_idx = np.argmin(pbest_fitness)
                if pbest_fitness[best_idx] < gbest_fitness:
                    gbest_x = np.copy(pbest_x[best_idx])
                    gbest_fitness = pbest_fitness[best_idx]

                # ✅ PSO参数设置
                max_iter = maxgen
                cp = 2  # 个体学习因子
                cg = 2  # 全局学习因子
                w = (2 - 1.6 * (i + 1) / (max_iter + 1))  # 惯性权重

                # ✅ 速度更新公式
                n_dim = SpatialVarFun.ParametersNO
                r1 = np.random.rand(sizepop, n_dim)
                r2 = np.random.rand(sizepop, n_dim)
                LB = self.LB.copy()
                UB = self.UB.copy()
                lb_pso, ub_pso = np.array(LB) * np.ones(n_dim), np.array(UB) * np.ones(n_dim)
                v_high = ub_pso - lb_pso

                # 速度更新：v(t+1) = w*v(t) + c1*r1*(pbest - x) + c2*r2*(gbest - x)
                dV_global = w * dV_global + cp * r1 * (pbest_x - X_PSO) + cg * r2 * (gbest_x - X_PSO)

                # ✅ 位置更新：x(t+1) = x(t) + v(t+1)
                X_PSO = X_PSO + dV_global

                # ✅ 边界检查：如果超出边界，用随机值替换
                mask = np.random.uniform(low=lb_pso, high=ub_pso, size=(sizepop, n_dim))
                X_PSO = np.where(X_PSO < lb_pso, mask, X_PSO)
                X_PSO = np.where(X_PSO > ub_pso, mask, X_PSO)

                # ✅ K参数约束检查
                f = list(range(MuskingumK_pos, lenchrom, SpatialVarFun.no_parameters))
                for index in range(sizepop):
                    flag = 0
                    while flag == 0:
                        local_lb = lb_pso.copy()
                        local_ub = ub_pso.copy()
                        for ii in range(len(f)):
                            index1 = MuskingumK_pos + ii * SpatialVarFun.no_parameters
                            local_lb[index1] = 1 / (2 * (1 - X_PSO[index, index1 + 1]))
                            local_ub[index1] = 1 / (2 * X_PSO[index, index1 + 1])
                            if X_PSO[index, index1] > local_ub[index1]:
                                X_PSO[index, index1] = local_lb[index1] + (local_ub[index1] - local_lb[index1]) * 0.99
                            elif X_PSO[index, index1] < local_lb[index1]:
                                X_PSO[index, index1] = local_lb[index1] + (local_ub[index1] - local_lb[index1]) * 0.01

                        flag = con(lenchrom, local_lb, local_ub, X_PSO[index, :], MuskingumK_pos)

                # ✅ 随机筛选NrPoints个个体
                selected_indices = np.random.choice(sizepop, NrPoints, replace=False)

                # ✅ 创建筛选后的种群结构
                individuals_pso_selected = {
                    'fitness': np.zeros(NrPoints),
                    'chrom': X_PSO[selected_indices, :].copy(),
                    'Itot': np.zeros(NrPoints)
                }

                # ✅ 只对NrPoints个个体计算适应度
                for j in range(NrPoints):
                    par = individuals_pso_selected['chrom'][j]
                    individuals_pso_selected['fitness'][j] = func(par)

                # 找到最小适应度
                newbestfitness, newbestindex = np.min(individuals_pso_selected['fitness']), np.argmin(
                    individuals_pso_selected['fitness'])

                if bestfitness > newbestfitness:
                    bestfitness = newbestfitness
                    bestindex = newbestindex
                    bestchrom = individuals_pso_selected['chrom'][bestindex, :]

                # 记录所有适应度和染色体
                trace_all[0] = np.concatenate([trace_all[0], individuals_pso_selected['fitness']])
                trace_all[1] = np.concatenate([trace_all[1], individuals_pso_selected['chrom']])

                bestindex = np.argmin(trace_all[0])
                bestfitness = trace_all[0][bestindex]
                bestchrom = trace_all[1][bestindex]
                print('第', i + 1, '次PSO操作最优适应度为：', bestfitness)

                # ✅ 直接使用NrPoints个子代
                PSO_fitness = individuals_pso_selected['fitness']
                PSO_chrom = individuals_pso_selected['chrom']
                PSO_Itot = np.full(NrPoints, Nr_PSO[qq] + 1)

            # ==================== SCEUA算法 ====================
            Nr_SCEUA = [ii for ii, alg in enumerate(ALG) if alg == 'SCEUA']
            Nc = len(Nr_SCEUA)
            for qq in range(Nc):
                print('开始第', i + 1, '次SCEUA操作')
                NrPoints = int(N[Nr_SCEUA[qq]])

                # ✅ 基于全部父代进行SCEUA操作
                individuals_sceua = copy.deepcopy(individuals)
                bl = self.LB.copy()
                bu = self.UB.copy()

                def sort_population(x, xf):
                    """根据适应度排序种群"""
                    paired = sorted(zip(x, xf), key=lambda item: item[1])
                    sorted_x = [point for point, _ in paired]
                    sorted_xf = [fval for _, fval in paired]
                    return sorted_x, sorted_xf

                def partition_complexes(k, x, xf, ngs, npg):
                    """划分复形"""
                    cx = []
                    cf = []
                    for j in range(npg):
                        idx = k + ngs * j
                        cx.append(x[idx][:])
                        cf.append(xf[idx])
                    return cx, cf

                def getpnt(xi, std, snew, bl, bu):
                    ibound_list = [True]

                    while ibound_list[0]:
                        for j in range(nopt):
                            snew[j] = bl[j] + numpy.random.rand() * (bu[j] - bl[j])

                        chkcst(snew, bl, bu, ibound_list)
                    return

                def chkcst(xx, bl, bu, ibound_list: list):
                    ibound_list[0] = True

                    for i in range(nopt):
                        if xx[i] < bl[i] or xx[i] > bu[i]:
                            return

                    f = list(range(MuskingumK_pos, lenchrom, SpatialVarFun.no_parameters))
                    flag = 0
                    while flag == 0:
                        local_bl = bl.copy()
                        local_bu = bu.copy()
                        for ii in range(len(f)):
                            index1 = MuskingumK_pos + ii * SpatialVarFun.no_parameters
                            local_bl[index1] = 1 / (2 * (1 - xx[index1 + 1]))
                            local_bu[index1] = 1 / (2 * xx[index1 + 1])
                            if xx[index1] > local_bu[index1]:
                                xx[index1] = local_bl[index1] + (local_bu[index1] - local_bl[index1]) * 0.99
                            elif xx[index1] < local_bl[index1]:
                                xx[index1] = local_bl[index1] + (local_bu[index1] - local_bl[index1]) * 0.01

                        flag = con(lenchrom, local_bl, local_bu, xx, MuskingumK_pos)

                    ibound_list[0] = False

                def cce(cx, cf, functn, bl, bu, nps, alpha, beta, nopt, npg):
                    """复形演化"""
                    s = [[None] * nopt for _ in range(nps)]
                    sf = [None] * nps
                    sb = [None] * nopt
                    sw = [None] * nopt
                    ce = [None] * nopt
                    snew = [None] * nopt
                    par = [None] * (nps - 1)
                    lcs = [None] * nps
                    wts = [None] * npg
                    vals = []
                    valsWithIndices = []

                    fw = 0.0
                    fnew = 0.0
                    ibound_list = [True]
                    xnstd = [0.1] * nopt

                    for i in range(npg):
                        wts[i] = npg - i

                    for ibeta in range(beta):
                        vals.clear()
                        valsWithIndices.clear()

                        for iter in wts:
                            vals.append(math.pow(random.uniform(0, 1), 1.0 / iter))

                        for i in range(npg):
                            valsWithIndices.append((i, vals[i]))

                        valsWithIndices.sort(key=lambda x: x[1], reverse=True)

                        for i in range(nps):
                            lcs[i] = valsWithIndices[i][0]

                        lcs.sort()

                        for i in range(nps):
                            s[i] = cx[lcs[i]][:]
                            sf[i] = cf[lcs[i]]

                        for ialpha in range(alpha):
                            sb = s[0][:]
                            sw = s[-1][:]

                            fw = sf[-1]

                            for j in range(nopt):
                                for i in range(nps - 1):
                                    par[i] = s[i][j]

                                ce[j] = sum(par) / float(nps - 1)

                            for j in range(nopt):
                                snew[j] = 2 * ce[j] - sw[j]

                            chkcst(snew, bl, bu, ibound_list)

                            if ibound_list[0]:
                                getpnt(sb, xnstd, snew, bl, bu)

                            fnew = functn(snew)

                            if fnew < fw:
                                s[-1] = snew[:]
                                sf[-1] = fnew
                            else:
                                for j in range(nopt):
                                    snew[j] = (ce[j] + sw[j]) / 2.0

                                fnew = functn(snew)

                                if fnew < fw:
                                    s[-1] = snew[:]
                                    sf[-1] = fnew
                                else:
                                    getpnt(sb, xnstd, snew, bl, bu)

                                    fnew = functn(snew)

                                    s[-1] = snew[:]
                                    sf[-1] = fnew

                            sort_population(s, sf)

                        for i in range(nps):
                            cx[lcs[i]] = s[i][:]
                            cf[lcs[i]] = sf[i]

                        sort_population(cx, cf)
                    return cx, cf

                def shuffle_complexes(k, x, xf, cx, cf, ngs, npg):
                    """洗牌复形"""
                    for j in range(npg):
                        idx = k + ngs * j
                        x[idx] = cx[j][:]
                        xf[idx] = cf[j]
                    return x, xf

                nopt = len(bl)
                ngs = 2
                npg = 25
                nps = 12
                alpha = 1
                beta = 12

                # ✅ 将numpy数组转换为列表（SCEUA内部使用列表）
                x = individuals_sceua["chrom"].tolist()
                xf = individuals_sceua["fitness"].tolist()

                x, xf = sort_population(x, xf)

                for k in range(ngs):
                    cx, cf = partition_complexes(k, x, xf, ngs, npg)
                    cx, cf = cce(cx, cf, func, bl, bu, nps, alpha, beta, nopt, npg)
                    x, xf = shuffle_complexes(k, x, xf, cx, cf, ngs, npg)

                x, xf = sort_population(x, xf)

                # ✅ 将结果转换回numpy数组
                for j in range(sizepop):
                    individuals_sceua['chrom'][j] = np.array(x[j])
                    individuals_sceua['fitness'][j] = xf[j]

                # ✅ 随机筛选NrPoints个个体
                selected_indices = np.random.choice(sizepop, NrPoints, replace=False)

                # ✅ 创建筛选后的种群结构（这些个体已经在SCEUA中计算过适应度）
                individuals_sceua_selected = {
                    'fitness': individuals_sceua['fitness'][selected_indices].copy(),
                    'chrom': individuals_sceua['chrom'][selected_indices, :].copy(),
                    'Itot': np.zeros(NrPoints)
                }

                # ✅ SCEUA特殊：因为算法内部已经调用了func，所以这里不需要重新计算适应度
                # 但为了保持一致性和确保最新值，可以选择重新计算或直接使用

                # 找到最小适应度
                newbestfitness, newbestindex = np.min(individuals_sceua_selected['fitness']), np.argmin(
                    individuals_sceua_selected['fitness'])

                if bestfitness > newbestfitness:
                    bestfitness = newbestfitness
                    bestindex = newbestindex
                    bestchrom = individuals_sceua_selected['chrom'][bestindex, :]

                trace_all[0] = np.concatenate([trace_all[0], individuals_sceua_selected['fitness']])
                trace_all[1] = np.concatenate([trace_all[1], individuals_sceua_selected['chrom']])

                bestindex = np.argmin(trace_all[0])
                bestfitness = trace_all[0][bestindex]
                bestchrom = trace_all[1][bestindex]
                print('第', i + 1, '次SCEUA操作最优适应度为：', bestfitness)

                # ✅ 直接使用NrPoints个子代
                SCEUA_fitness = individuals_sceua_selected['fitness']
                SCEUA_chrom = individuals_sceua_selected['chrom']
                SCEUA_Itot = np.full(NrPoints, Nr_SCEUA[qq] + 1)

            # ==================== 合并父代和所有子代 ====================
            # 合并五种算法生成的子代
            combined_fitness = np.concatenate([CPSGA_fitness, DE_fitness, GA_fitness, PSO_fitness, SCEUA_fitness])
            combined_chrom = np.vstack([CPSGA_chrom, DE_chrom, GA_chrom, PSO_chrom, SCEUA_chrom])
            combined_Itot = np.concatenate([CPSGA_Itot, DE_Itot, GA_Itot, PSO_Itot, SCEUA_Itot])

            # ✅ 将父代和子代合并
            combined_individuals = {
                'fitness': np.concatenate([individuals['fitness'], combined_fitness]),
                'chrom': np.vstack([individuals['chrom'], combined_chrom]),
                'Itot': np.concatenate([individuals['Itot'], combined_Itot])
            }

            # ✅ 从父代+子代中筛选出最优的sizepop个作为下一代父代
            b_new = np.argsort(combined_individuals['fitness'])  # 从小到大
            selected_indices = b_new[:sizepop]
            ALL_fitness = combined_individuals['fitness'][selected_indices]
            ALL_chrom = combined_individuals['chrom'][selected_indices, :]
            ALL_Itot = combined_individuals['Itot'][selected_indices]

            # 统计每种算法在下一代中的数量
            CPSGA_value = Nr_CPSGA[0] + 1
            count_CPSGA = np.sum(ALL_Itot == CPSGA_value)
            DE_value = Nr_DE[0] + 1
            count_DE = np.sum(ALL_Itot == DE_value)
            GA_value = Nr_GA[0] + 1
            count_GA = np.sum(ALL_Itot == GA_value)
            PSO_value = Nr_PSO[0] + 1
            count_PSO = np.sum(ALL_Itot == PSO_value)
            SCEUA_value = Nr_SCEUA[0] + 1
            count_SCEUA = np.sum(ALL_Itot == SCEUA_value)

            # 动态调整下一代各算法的数量
            minN = 3
            Number_old = history[i]
            Number_new = [0, 0, 0, 0, 0, 0]

            # 计算总的适应度贡献率
            total_contribution = (count_CPSGA / Number_old[0]) + (count_DE / Number_old[1]) + \
                                 (count_GA / Number_old[2]) + (count_PSO / Number_old[3]) + \
                                 (count_SCEUA / Number_old[4])

            Number_new[0] = max(math.ceil(sizepop * (count_CPSGA / Number_old[0]) / total_contribution), minN)
            Number_new[1] = max(math.ceil(sizepop * (count_DE / Number_old[1]) / total_contribution), minN)
            Number_new[2] = max(math.ceil(sizepop * (count_GA / Number_old[2]) / total_contribution), minN)
            Number_new[3] = max(math.ceil(sizepop * (count_PSO / Number_old[3]) / total_contribution), minN)
            Number_new[4] = max(math.ceil(sizepop * (count_SCEUA / Number_old[4]) / total_contribution), minN)

            # 修正误差
            diff = sum(Number_new[0:5]) - sizepop
            if diff != 0:
                max_index = Number_new.index(max(Number_new[0:5]))
                Number_new[max_index] -= diff
                # 再次确保不低于 minN
                if Number_new[max_index] < minN:
                    shortfall = minN - Number_new[max_index]
                    Number_new[max_index] = minN
                    for ii in sorted(range(5), key=lambda x: -Number_new[x]):
                        if ii != max_index and Number_new[ii] - shortfall >= minN:
                            Number_new[ii] -= shortfall
                            break
                    else:
                        raise ValueError("无法调整以满足所有值 ≥ minN 且和为 sizepop 的条件。")

            Number_new[5] = sum(Number_new[0:5])
            history[i + 1] = Number_new

            # ✅ 更新下一代的父代种群（重置Itot为0）
            ALL_Itot = np.full(sizepop, 0)
            individuals = {'fitness': ALL_fitness, 'chrom': ALL_chrom, 'Itot': ALL_Itot}

            # 计算一次迭代后运行时间
            end_time = time.time()
            model_time = end_time - start_time

            # 找到最小和最大适应度的染色体及它们在种群中的位置
            avgfitness = np.sum(individuals['fitness']) / sizepop
            newbestfitness, newbestindex = np.min(individuals['fitness']), np.argmin(individuals['fitness'])

            # 代替上一次进化中最好的染色体
            if bestfitness > newbestfitness:
                bestfitness = newbestfitness
                bestindex = newbestindex
                bestchrom = individuals['chrom'][bestindex, :]

            # 记录每一代进化中最好的适应度和平均适应度
            trace.append([avgfitness, bestfitness])
            time_trace.append(model_time)
            par_trace.append(bestchrom)

        # ==================== 迭代结束，输出结果 ====================
        bestindex = np.argmin(trace_all[0])
        best_x = trace_all[0][bestindex]
        best_y = trace_all[1][bestindex]

        # 提取每一代的最佳适应度值
        fitness_values = [result[1] for result in trace]
        print('best_x:', best_x, '\n', 'best_y:', best_y)

        # 保存每一代的所有适应度到txt文件
        np.savetxt(par_result_path + f'fitness_all.txt', trace_all[0], fmt='%.2f')

        # 绘制进化过程中的最优适应值
        gen_numbers = range(1, len(time_trace) + 1)
        plt.plot(gen_numbers, fitness_values, marker='o', linestyle='-', color='b')
        plt.title(f'MACA-HMC Optimization Process')
        plt.xlabel('generation')
        plt.ylabel('Best fitness values')
        plt.savefig(par_result_path + f'MACA_HMC_Optimization_Process.png')

        # 创建ExcelWriter对象
        write1 = pd.ExcelWriter(par_result_path + f'parameter.xlsx', engine='openpyxl')
        write2 = pd.ExcelWriter(par_result_path + f'parameter_time.xlsx', engine='openpyxl')

        # 保存某代参数值、最优适应度和耗时
        for j in save_indices:
            data = {
                "参数名": xname,
                '参数值': par_trace[j - 1],
                '最优适应度': fitness_values[j - 1],
                '耗时': time_trace[j - 1]
            }
            df = pd.DataFrame(data)
            df.to_excel(write1, sheet_name=f'第{j}代', index=True)

        write1.close()

        # 保存逐代最优适应度和耗时
        data = {
            '最优适应度': fitness_values,
            '耗时': time_trace
        }
        df = pd.DataFrame(data)
        df.to_excel(write2, index=True)
        write2.close()

        self.Parameters = np.array(best_y)
        self.OFvalue = best_x

        # 将 history 转换为 DataFrame
        df = pd.DataFrame(history, columns=["CPSGA", "DE", "GA", "PSO", "SCEUA", "TOT"])

        # 保存为 Excel 文件
        df.to_excel(par_result_path + 'Generation.xlsx', index=False)

        # 绘制图像
        plt.figure(figsize=(10, 6))

        x_values = list(range(1, int(maxgen) + 2))

        # 遍历 DataFrame 的列，绘制每一列
        for column in df.columns[0:]:
            plt.plot(x_values, df[column], label=column)

        plt.title('Metrics over Generations')
        plt.xlabel('Generation')
        plt.ylabel('Metrics')
        plt.legend()
        plt.grid()
        plt.savefig(par_result_path + 'generations.png', dpi=300, bbox_inches='tight')
        plt.show()

        return best_x, best_y, trace