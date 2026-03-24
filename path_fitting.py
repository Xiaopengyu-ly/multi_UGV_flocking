import numpy as np
from scipy.optimize import curve_fit
from scipy.interpolate import InterpolatedUnivariateSpline
import matplotlib.pyplot as plt
import kalman_filter as Kalman
import route_planning as rtplan
# 定义参数曲线的参数化函数
def parametric_curve(t, a, b, c, d , e, f):
    x = a * t**5 + b * t**4 + c * t**3 + d * t**2 + e * t + f
    return x
def parametric_curve_1(t, a, b):
    x = a * t + b
    return x
def fit_path(a,exsize):
    a = np.array(a)
    t_data = np.arange(len(a))
    x_data = a[:, 0]
    y_data = a[:, 1]
    # 等距取点
    num_points_on_curve = exsize*(len(a)-1)  # 选择取点的数量
    t_points_on_curve = np.linspace(0, len(a) - 1, num_points_on_curve)
    if len(a) > 3:
        # 创建x轴和y轴的样条插值器
        x_spline = InterpolatedUnivariateSpline(t_data, x_data)
        y_spline = InterpolatedUnivariateSpline(t_data, y_data)
        # 计算插值后的x和y坐标
        x_points_on_curve = x_spline(t_points_on_curve)
        y_points_on_curve = y_spline(t_points_on_curve)
    else:
        # 进行参数曲线拟合
        initial_guess = (0.5, 0.5)  # 初始化拟合参数
        x_params, _ = curve_fit(parametric_curve_1, t_data, x_data, p0=initial_guess)
        y_params, _ = curve_fit(parametric_curve_1, t_data, y_data, p0=initial_guess)
        x_points_on_curve = parametric_curve_1(t_points_on_curve, *x_params)
        y_points_on_curve = parametric_curve_1(t_points_on_curve, *y_params)
    fited_path = [(x_points_on_curve[i],y_points_on_curve[i]) for i in range(num_points_on_curve)]
    return fited_path,num_points_on_curve

def dri_path(a, exsize):
    a = np.array(a)
    t_data = np.arange(len(a))  # 假设这是原始数据的索引，用于线性插值
    x_data = a[:, 0]
    y_data = a[:, 1]
    
    # 等距取点
    num_points_on_curve = exsize * (len(a) - 1)  # 选择取点的数量
    
    # 创建新的等间距的x轴，用于插值
    new_t_data = np.linspace(t_data.min(), t_data.max(), num_points_on_curve)
    
    # 对x和y分别进行线性插值
    new_x_data = np.interp(new_t_data, t_data, x_data)
    new_y_data = np.interp(new_t_data, t_data, y_data)
    
    # 将插值后的x和y组合成最终的数组
    interpolated_points = np.column_stack((new_x_data, new_y_data))
    
    return interpolated_points

def calculate_repulsion_cost(distance_squared):
    # 根据距离平方计算排斥成本，这里为正态函数类型的人工势场
    # if distance_squared <= 2:
    #     return 2000
    # else:
    mu = 0 # 均值
    sigma = 1.0 # 标准差
    repulsion_cost = 3000 * (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((distance_squared - mu) / sigma) ** 2)
    return repulsion_cost 

def fit_all_path(a):
    fited_path,num_points_on_curve = fit_path(a,5)
    
    return fited_path, num_points_on_curve

def track_fit_path(car_pos_any,fited_path,num_points_on_curve,iter,velo):
    if iter+velo <= num_points_on_curve-1:
        diff = np.array([fited_path[iter + velo][0] - fited_path[iter][0],fited_path[iter + velo][1] - fited_path[iter][1]])
        direction = diff
        velocity1 =  direction
        car_pos_any += velocity1
        iter += velo
    else:
        try:
            diff = np.array([fited_path[-1][0] - fited_path[iter][0],fited_path[-1][1] - fited_path[iter][1]])
        except:
            diff = np.array([0,0])
        direction = diff
        velocity1 =  direction
        car_pos_any += velocity1
        iter += velo
    return car_pos_any,iter
from matplotlib import rcParams
# 设置全局字体为Arial
rcParams['font.family'] = 'simsun'

# 可选：进一步细化字体设置，例如设置字体大小
rcParams['font.size'] = 10
grid_map = np.zeros((30,30))
#      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,1,0,0,0,0,0,0,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,1,1,1,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,1,0,0,0,1,1,1,0,1,0,1,1,0,0,0,0,0,0,0,0,0,0,0],
#      [0,1,1,0,0,0,1,0,0,1,0,0,0,0,0,1,0,1,1,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,1,1,0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,0,0,1,0,0,1,0,1,1,1,1,1,0,1,1,1,1,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,1,1,0,0,0,1,0,1,0,1,1,1,1,0,0,0,0,0,1,1,1,1,0,0,0,0,0,0],
#      [0,0,1,1,0,0,1,1,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,0,0,0,0,0,0,1,1,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,1,1,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
#      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]]) 

# # 生成测试数据
# # a = [(4, 15), (5, 16), (6, 16), (7, 16), (8, 16), (9, 16), (10, 17), (10, 18), (10, 19), (11, 20), (12, 20), (13, 20), (14, 20), (15, 21), (15, 22), (15, 23), (15, 24), (16, 25), (17, 25), (18, 25), (19, 25), (20, 25), (21, 25), (22, 25), (23, 25), (24, 24), (24, 23), (24, 22), (24, 21), (25, 20), (25, 19), (25, 18), (24, 17), (24, 16)]
# obstacles = [(10, 10), (15, 20),(20,20), (25, 20),(12,24),(25,23),(14,15),(16,13)]
# # obstacles = np.array([[i, j] for i in range(grid_map.shape[0]) for j in range(grid_map.shape[1]) if grid_map[i][j] == 1])
# car_pos_any = np.array([[14, 9]])
# car_pos_any = car_pos_any.astype(float)
# target_pos = (21, 23)
# # target_pos_1 = (8,5)
# infMap = rtplan.influence_Map(obstacles,10)
# int_car_pos_any = np.array(np.round(car_pos_any[0]).astype(int))
# path,cost = rtplan.a_star_algorithm(int_car_pos_any, target_pos, obstacles, infMap)

# # 绘制拟合曲线、原始数据和取点结果
# plt.figure()
# # for i in range(len(path) - 1):
# #     plt.plot([path[i][0], path[i + 1][0]], [path[i][1], path[i + 1][1]], color='red',linewidth=2)         
# plt.imshow(grid_map.T,cmap="gray_r")
# for obs in obstacles:
#     label = "障碍物"  if obs[0] == 10 else None
#     plt.plot(obs[0], obs[1], 'wo', markersize=15, markeredgecolor='black',label=label)

# if not path ==[]:
#     fited_path = []
#     path[0] = (path[0][0],path[0][1])
#     fited_path, num_points_on_curve = fit_all_path(path)
#     fited_path_d= dri_path(path,10)
# print(num_points_on_curve)
# # 将真实值和估计值可视化为散点图
# estimated_positions = Kalman.pos_predict(fited_path)
# estimated_x_positions = [est_pos[0] for est_pos in estimated_positions]#
# estimated_y_positions = [est_pos[1] for est_pos in estimated_positions]#
# path_acc = [[fited_path[i][0]-estimated_x_positions[i],fited_path[i][1]-estimated_y_positions[i]] for i in range(num_points_on_curve)]
# path_acc.append([0,0])
# estimated_positions_d = Kalman.pos_predict(fited_path_d)
# estimated_x_positions_d = [est_pos[0] for est_pos in estimated_positions_d]#
# estimated_y_positions_d = [est_pos[1] for est_pos in estimated_positions_d]#
# path_acc_d = [[fited_path_d[i][0]-estimated_x_positions_d[i],fited_path_d[i][1]-estimated_y_positions_d[i]] for i in range(len(fited_path_d))]
# path_acc_d.append([0,0])
# cost_t = []
# for i in range(num_points_on_curve-1):
#     cost = 0
#     for obs in obstacles:
#         dist_squared = ((fited_path[i][0]-obs[0]) ** 2) + ((fited_path[i][1]-obs[1]) ** 2)
#         if dist_squared <= 12 :
#             cost = max(calculate_repulsion_cost(dist_squared),cost)
#     cost_t.append(cost)
#     # plt.plot([fited_path[i][0],fited_path[i][0] + 20*path_acc[i][0][0] ], [fited_path[i][1], fited_path[i][1]+ 20*path_acc[i][1][0]], color='green',linewidth=1)
#     # plt.scatter(fited_path[i][0], fited_path[i][1], color='blue',s=3)
#     label = "拟合后路径"  if i==0 else None
#     plt.plot([fited_path[i][0], fited_path[i + 1][0]], [fited_path[i][1], fited_path[i + 1][1]], color='blue',linewidth=1.5,label=label)

# i = 0
# v = 6
# while i+v <= num_points_on_curve-1:
#     label = "路径取点"  if i==0 else None
#     plt.plot(car_pos_any[0][0], car_pos_any[0][1], 'ko', markersize=3,label=label)
#     car_pos_any[0] ,i = track_fit_path(car_pos_any[0],fited_path, num_points_on_curve,i,v)
# plt.plot(car_pos_any[0][0], car_pos_any[0][1], 'ko', markersize=3,label=label)
# diff = np.array([fited_path[-1][0] - fited_path[i][0],fited_path[-1][1] - fited_path[i][1]])
# direction = diff
# velocity =  direction
# car_pos_any += velocity
# plt.plot(car_pos_any[0][0], car_pos_any[0][1], 'ko', markersize=3,label=label)
# plt.xlim(0,30)
# plt.ylim(0,30)
# plt.xlabel('X坐标')
# plt.ylabel('Y坐标')
# plt.legend(loc='upper left')
# plt.savefig('D:\新文件夹\毕业设计\拟合后路径.png', dpi=400)
# plt.show()
# # plt.xlabel('Number of Points on Path')
# # plt.ylabel('Max Repulsive Cost')
# # plt.title('The original path vs Fitted Path')
# # fited_path_d= dri_path(path,10)
# # print(len(fited_path_d))
# cost_d = []
# for i in range(len(fited_path_d)-1):
#     cost = 0
#     for obs in obstacles:
#         dist_squared = ((fited_path_d[i][0]-obs[0]) ** 2) + ((fited_path_d[i][1]-obs[1]) ** 2)
#         if dist_squared <= 12 :
#             cost = max(calculate_repulsion_cost(dist_squared),cost)
#     cost_d.append(cost)
# t = [i for i in range(num_points_on_curve-1)]
# plt.plot(t,cost_t, 'b-',linewidth=1.5,label = '拟合后路径')
# plt.plot(t,cost_d, 'r--',linewidth=1.5,label = '原路径插值')
# plt.ylabel('排斥成本')
# plt.xlabel('循迹时间')
# plt.legend()
# plt.savefig('D:\新文件夹\毕业设计\拟合后路径排斥成本.png', dpi=400)
# plt.show()


# t = [i for i in range(num_points_on_curve-1)]
# acc = [path_acc[i][0][0]+path_acc[i][1][0] for i in range(num_points_on_curve-1)]
# acc_d = [path_acc_d[i][0][0]+path_acc_d[i][1][0] for i in range(num_points_on_curve-1)]
# plt.plot(t,acc, 'b-',linewidth=1.5,label = '拟合路径加速度')
# plt.plot(t,acc_d, 'r--',linewidth=1.5,label = '原路径加速度')
# plt.xlabel('循迹时间')
# plt.ylabel('加速度大小')
# plt.legend()
# plt.savefig('D:\新文件夹\毕业设计\比较路径平滑程度.png', dpi=400)
# plt.show()