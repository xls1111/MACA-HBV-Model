# -*- coding: utf-8 -*-
import datetime as dt
import os
import numpy as np
from osgeo import gdal
import time
import statista.metrics as PC
from matplotlib import pyplot as plt
import pandas as pd

from calibration import Calibration
import Hapi.rrm.hbv_bergestrom92 as HBV
from Hapi.rrm.distparameters_modified import DistParameters as DP
from Hapi.run import Run

# 读取数据路径
path = r'./Data'
SaveTo = r'./Results/'
suffix = "10km"
PrecPath = path + "/prec/" + suffix + "/"
Evap_Path = path + "/evap/" + suffix + "/"
TempPath = path + "/temp/" + suffix + "/"
FlowAccPath = path + "/GIS/fac_" + str(suffix) + ".tif"
FlowDPath = path + "/GIS/fdr_" + str(suffix) + ".tif"

# 模型输入
CatArea = 25780.3
InitialCond = [0, 1, 1, 1, 0]
Snow = False

# 结果存放在以运行模拟时的日期为名的文件夹内tg
today = dt.datetime.now().strftime("%Y%m%d")
time_now = dt.datetime.now().strftime("%H%M%S")
result_path = SaveTo + today + '_' + time_now + os.path.sep + r'/'
if not os.path.exists(result_path):
    os.makedirs(result_path)
    print(f"创建{today}目录成功")
else:
    print(f"{today}目录已存在，无需新建")

# 读取数据
start_date = "2010-07-16"
end_date = "2010-09-19"
name = "Shaying"
Shaying = Calibration(name, start_date, end_date, SpatialResolution="distributed")
Shaying.readRainfall(PrecPath)
Shaying.readTemperature(TempPath)
Shaying.readET(Evap_Path)
Shaying.readFlowAcc(FlowAccPath)
Shaying.readFlowDir(FlowDPath)
Shaying.readLumpedModel(HBV, CatArea, InitialCond)
UB = np.loadtxt(path + "/calibration/UB_dis_" + str(suffix) + ".txt", usecols=0)
LB = np.loadtxt(path + "/calibration/LB_dis_" + str(suffix) + ".txt", usecols=0)
Shaying.readParametersBounds(UB, LB, Snow)

# 读取参数名
with open(path + "/calibration/UB_dis_" + str(suffix) + "_new" + ".txt", 'r') as f:
    lines = f.readlines()
# 创建一个列表来存储参数名
xname = []
# 遍历每一行
for line in lines:
    # 分割行以获取参数名
    param_name = line.split('\t')[1].strip()
    # 将参数名添加到列表中
    xname.append(param_name)

# 获取参数个数
nopt = len(xname)

raster = gdal.Open(path + "/HRUS/SYH10km_2010.tif")
no_parameters = 12
no_lumped_par = 4
lumped_par_pos = [5, 6, 7, 8]
no_dis_params = no_parameters - no_lumped_par
SpatialVarFun = DP(raster, no_parameters, no_lumped_par=no_lumped_par, lumped_par_pos=lumped_par_pos, HRUs=1, Function=4)
print("Number of parameters = " + str(SpatialVarFun.ParametersNO))
Shaying.readGaugeTable(path + "/stations/gauges" + str(suffix) + ".csv", FlowAccPath)
GaugesPath = path + "/stations/"
Shaying.readDischargeGauges(GaugesPath, column="id", fmt="%Y-%m-%d")

# 定义目标函数
coordinates = Shaying.GaugesTable[["id", "x", "y", "weight"]][:]
OF_args = [coordinates]


def OF(Qobs, coordinates):
    Shaying.extractDischarge_cal(Factor=Shaying.GaugesTable['area ratio'].tolist(), discharge="daily")
    all_errors = []
    # error for all internal stations
    for i in range(len(coordinates)):
        all_errors.append((PC.RMSE(Qobs.loc[:, Qobs.columns[0]], Shaying.Qsim[:, i])))
    error = sum(all_errors)
    # print(round(error), 3)
    return error


Shaying.readObjectiveFn(OF, OF_args)

# 记录开始时间
start_time = time.time()

# 运行混沌粒子群遗传算法
size_pop = 50
max_iter = 200
pcross = 0.95
prob_mut = 0.05
MuskingumK_pos = 6
save_indices = [1, 2, 3, 5, 10, 20, 30, 40, 50, 70, 100, 150, 200]
# save_indices = [1]
ALG = ["CPSGA", "DE", "GA", "PSO", "SCEUA"]
N = [10, 10, 10, 10, 10, 50]
OptimizationArgs = [size_pop, max_iter, pcross, prob_mut, MuskingumK_pos, result_path, start_time, xname, save_indices, ALG, N]
cal_parameters = Shaying.runCalibration_MACA_HMC_2(SpatialVarFun, OptimizationArgs, printError=1)

# 保存参数率定结果
SpatialVarFun.Function(Shaying.Parameters)
SpatialVarFun.saveParameters(result_path)

# 运行模型
Shaying.Parameters = SpatialVarFun.Par3d
Run.RunHapi(Shaying)

# 计算模型表现情况
Metrics = dict()
Shaying.extractDischarge_cal(Factor=Shaying.GaugesTable['area ratio'].tolist(), discharge="daily")
result_performance = ""

for i in range(len(Shaying.GaugesTable)):
    gaugeid = Shaying.GaugesTable.loc[i, 'id']
    Metrics['RMSE'] = PC.RMSE(Shaying.QGauges.loc[:, Shaying.QGauges.columns[i]], Shaying.Qsim[:, i])
    Metrics['NSE'] = PC.NSE(Shaying.QGauges.loc[:, Shaying.QGauges.columns[i]], Shaying.Qsim[:, i])
    Metrics['NSEhf'] = PC.NSEHF(Shaying.QGauges.loc[:, Shaying.QGauges.columns[i]], Shaying.Qsim[:, i])
    Metrics['KGE'] = PC.KGE(Shaying.QGauges.loc[:, Shaying.QGauges.columns[i]], Shaying.Qsim[:, i])
    Metrics['WB'] = PC.WB(Shaying.QGauges.loc[:, Shaying.QGauges.columns[i]], Shaying.Qsim[:, i])
    Metrics['Pearson CC'] = PC.PearsonCorre(Shaying.QGauges.loc[:, Shaying.QGauges.columns[i]], Shaying.Qsim[:, i])
    Metrics['R2'] = PC.R2(Shaying.QGauges.loc[:, Shaying.QGauges.columns[i]], Shaying.Qsim[:, i])
    # 在plotHydrograph方法中已通过日志输出信息，故在此处不再需要打印
    print("----------------------------------")
    print("Gauge - " + str(gaugeid))
    print("RMSE= " + str(round(Metrics['RMSE'], 2)))
    print("NSE= " + str(round(Metrics['NSE'], 2)))
    print("NSEhf= " + str(round(Metrics['NSEhf'], 2)))
    print("KGE= " + str(round(Metrics['KGE'], 2)))
    print("WB= " + str(round(Metrics['WB'], 2)))
    print("Pearson CC= " + str(round(Metrics['Pearson CC'], 2)))
    print("R2 = " + str(round(Metrics['R2'], 2)))
    result_performance += f"Gauge ID: {gaugeid}\n"
    result_performance += f"RMSE: {Metrics['RMSE']}\n"
    result_performance += f"NSE: {Metrics['NSE']}\n"
    result_performance += f"NSEhf: {Metrics['NSEhf']}\n"
    result_performance += f"KGE: {Metrics['KGE']}\n"
    result_performance += f"WB: {Metrics['WB']}\n"
    result_performance += f"Pearson CC: {Metrics['Pearson CC']}\n"
    result_performance += f"R2: {Metrics['R2']}\n"
    result_performance += "\n"

# 记录结束时间
end_time = time.time()
# 计算运行耗时
duration = end_time - start_time
print("程序运行耗时：", duration, "秒")
result_performance += f"程序运行耗时： {duration}秒\n"

# 保存模型表现结果
result_performance_path = result_path + "Results_performance_" + str(dt.datetime.now())[0:10] + ".txt"
with open(result_performance_path, "w") as txt_file:
    txt_file.write(result_performance)
print("模型表现结果已保存")

# 保存流量时间序列
result_picture_path = result_path

# 保存结果图
for i in range(len(Shaying.GaugesTable)):
    gaugeid = Shaying.GaugesTable.loc[i, 'id']
    title = "MACA-HMC algorithm"
    Shaying.plotHydrograph(start_date, end_date, 0, Title=title)

    # 生成图片文件名
    pic_name = title.replace(" ", "_")
    Picture_path = result_path + "Results_picture_" + pic_name + "_" + str(dt.datetime.now())[0:10] + ".png"

    # 保存结果图
    plt.savefig(Picture_path)

    # 显示图像
    plt.show()

# 保存模拟结果
df = pd.DataFrame(Shaying.Qsim)
df.to_excel(result_picture_path + "Results_discharge_CPSGA_" + str(dt.datetime.now())[0:10] + ".xlsx", index=False)
print("模拟结果已保存")