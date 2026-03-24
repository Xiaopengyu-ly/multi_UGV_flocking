# import tkinter as tk
# from tkinter import Tk, Canvas, ttk
# from PIL import Image, ImageDraw, ImageTk
# import numpy as np
# import heapq
# import matplotlib.pyplot as plt
# from collections import defaultdict

# def calculate_repulsion_cost(distance_squared):
#     dist_sq = distance_squared
#     mu = 0 # 均值
#     sigma = 1.0 # 标准差
#     repulsion_cost = 3000 * (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((dist_sq - mu) / sigma) ** 2)
#     return repulsion_cost 

# Grid_map = np.zeros([30,30])
# obstacles = [(10, 10), (15, 20),(20,20), (25, 20),(12,24),(25,23),(14,15),(16,13)]
# for obs in obstacles:
#     Grid_map[obs[0]][obs[1]]=1
# plt.imshow(Grid_map.T,cmap="gray_r")


# plt.show()
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap
# 设置全局字体为Arial
rcParams['font.family'] = 'simsun'

# 可选：进一步细化字体设置，例如设置字体大小
rcParams['font.size'] = 12

# 原始数据点坐标和值
obstacles = [(10, 10), (15, 20),(20,20), (25, 20),(12,24),(25,23),(14,15),(16,13)]
a = [(14, 9), (15, 10), (16, 11), (17, 11), (18, 12), (19, 13), (20, 14), (21, 15), (21, 16), (21, 17), (21, 18), (22, 19), (22, 20), (22, 21), (21, 22), (21, 23)]


# # 定义虚构函数
def func(x, y, agent_positions):
    mu = 0 # 均值
    sigma = 1.0 # 标准差
    repulsion_cost = np.zeros_like(x)
    for obs in obstacles:
        dist_sq = np.sqrt((x-obs[0]) ** 2 + (y-obs[1]) ** 2)#
        cost = 1500 * (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((dist_sq - mu) / sigma) ** 2)
        repulsion_cost += cost
    
    dist_sq_1 = np.sqrt((x-13) ** 2 + (y-13) ** 2)#-obs[0]
    cost_1 = 50*dist_sq_1

    # cost_2 = np.zeros_like(x, dtype=np.float64)
    # desired_distance = 3
    # repulsive_force_constant = 2.0
    # for j in range(len(agent_positions)):
    #     distance = np.sqrt((x - agent_positions[j][0])**2 + (y - agent_positions[j][1])**2)
    #     # 直接应用func_UGV_avoid函数计算排斥力的贡献，并乘以常数
    #     force_contribution = repulsive_force_constant * func_UGV_avoid(distance, desired_distance)
    #     cost_2 += force_contribution

    repulsion_cost += cost_1
    # repulsion_cost = np.maximum(cost, repulsion_cost)
    repulsion_cost = np.clip(repulsion_cost, 0, 1500)
    # repulsion_cost = func_UGV_avoid(dist_sq, 10)
    return repulsion_cost

# 定义虚构函数
def func_UGV_avoid(distance, desired_dis):
    raw_value = distance + (desired_dis**2)/(distance+0.000001) - desired_dis*2
    # # 使用np.clip进行限幅，确保结果在0到60之间
    limited_value = np.clip(raw_value, 0, 60)
    # raw_value = (desired_dis**2)/((distance-2)+0.000001)
    # #使用np.clip进行限幅，确保结果在0到60之间
    # limited_value = np.clip(raw_value, 0, 500)
    return 10*limited_value

# def func(x, y, agent_positions):
#     repulsion_cost = np.zeros_like(x, dtype=np.float64)
#     desired_distance = 3
#     repulsive_force_constant = 2.0
    
#     for j in range(len(agent_positions)):
#         distance = np.sqrt((x - agent_positions[j][0])**2 + (y - agent_positions[j][1])**2)
#         # 直接应用func_UGV_avoid函数计算排斥力的贡献，并乘以常数
#         force_contribution = repulsive_force_constant * func_UGV_avoid(distance, desired_distance)
#         repulsion_cost += force_contribution
#     return repulsion_cost

# 定义agent位置
agent_positions = np.array([[18, 17],[21, 18],[20, 21],[23, 18]])

# 创建网格数据
grid_x, grid_y = np.mgrid[0:30:0.01,0:30:0.01]#[-10:10:0.01, -10:10:0.01]#[15:25:0.01,15:25:0.01]#[0:30:0.2,0:30:0.2]
grid_z = func(grid_x, grid_y, agent_positions)#


# 创建一个大的figure对象
fig = plt.figure(figsize=(12, 8))
# 第一个子图：3D曲面图
ax3d = fig.add_subplot(111, projection='3d')
colors = [(0.0, 0.2, 0.2),(1.0, 1, 1)]  # 白色
            # 蓝色
custom_cmap = LinearSegmentedColormap.from_list("white_to_blue", colors)
surf = ax3d.plot_surface(grid_x, grid_y, grid_z, cmap=custom_cmap, edgecolor='none', zorder=10, vmin = 0,vmax = 1000)
zmin, zmax = np.min(grid_z), np.max(grid_z)
ax3d.set_zlim(zmin, 1500)
ax3d.plot(20,20,100,color='black',marker='o', zorder=5)
# # 绘制空间向量
# for i in range(len(a) - 1):
#     label = "路径" if i == 0 else None  # 只为第一个向量指定标签
#     ax3d.plot([a[i][0], a[i + 1][0]], [a[i][1], a[i + 1][1]], [100, 100], 
#               color='black', linewidth=3, marker='o', zorder=5, label=label)  
ax3d.set_xlabel('X坐标', fontsize=12, fontname='simsun')
ax3d.set_ylabel('Y坐标', fontsize=12, fontname='simsun')
ax3d.set_zlabel('势场函数值', fontsize=12, fontname='simsun')
# 显示图例
# ax3d.legend(loc='center')  # 尝试调整图例位置
# 手动创建一个axes用于colorbar，这里以figure的坐标系指定位置和大小
cax = fig.add_axes([0.15, 0.15, 0.01, 0.7]) # [left, bottom, width, height]
cbar = fig.colorbar(surf, shrink=0.1, aspect=2, ax=ax3d,cax=cax)
plt.tight_layout()
# plt.savefig('D:\新文件夹\毕业设计\障碍物势场.png', dpi=400)
plt.show()

# fig ,ax= plt.subplots(figsize=(12, 8))
# # # 定义向量的起点和终点坐标
# # vector_start = (5, 2, 0)
# # vector_end = (6, 4, 0)
# # 使用前面定义的颜色映射
# colors = [(1.0, 1.0, 1.0),  # 白色
#           (0.0, 0.5, 0.5)]  # 蓝色
# custom_cmap = LinearSegmentedColormap.from_list("white_to_blue", colors)
# # 绘制热力图
# cax = ax.imshow(grid_z.T, extent=[grid_x.min(), grid_x.max(), grid_y.min(), grid_y.max()], origin='lower', cmap=custom_cmap, vmin=0, vmax=650)
# # # 绘制空间向量
# # for i in range(len(a) - 1):
# #     label = "路径" if i == 0 else None  # 只为第一个向量指定标签
# #     ax.plot([a[i][0], a[i + 1][0]], [a[i][1], a[i + 1][1]],
# #               color='black', linewidth=3, marker='o', zorder=5, label=label)  
# # for obs in obstacles:
# #     label = "障碍物"  if obs[0] == 10 else None
# #     plt.plot(obs[0], obs[1], 'wo', markersize=15, markeredgecolor='black',label=label)
# # 添加颜色条
# cbar = fig.colorbar(cax, shrink=0.5, aspect=50, pad=0.02)
# cbar.ax.set_ylabel('势场函数值', fontsize=12, rotation=-90, va="bottom", fontname='simsun')
# # 设置坐标轴标签
# ax.set_xlabel('X坐标', fontsize=12, fontname='simsun')
# ax.set_ylabel('Y坐标', fontsize=12, fontname='simsun')
# # # 移除顶部和右侧的边框脊柱以减少杂乱
# # ax.spines[['top', 'right']].set_visible(False)
# # 确保刻度线和标签对齐
# ax.tick_params(top=False, right=False)
# ax.legend()
# # plt.savefig('D:\新文件夹\毕业设计\路径规划势场.png', dpi=400)
# plt.show()



# best_co = [184, 184, 184, 184, 184, 184, 183, 183, 181, 181, 181, 181, 181, 181, 178, 178, 178, 178, 175, 175, 175, 175, 175, 175, 175, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165]
# t = [i for i in range(len(best_co))]
# best_cost = [5*i for i in best_co]
# plt.plot(t,best_cost, color='red',linewidth=2)
# plt.xlabel('进化代数')
# plt.ylabel('巡逻路径成本')
# plt.show()