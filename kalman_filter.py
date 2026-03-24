import numpy as np
import matplotlib.pyplot as plt
from filterpy.kalman import KalmanFilter
from matplotlib import rcParams
# 设置全局字体为Arial
rcParams['font.family'] = 'simsun'
# 可选：进一步细化字体设置，例如设置字体大小
rcParams['font.size'] = 10

# 定义目标的运动模型函数
def target_motion(t):
    # 这里是一个例子：x 方向的多项式运动模型
    tx = 15+12*np.sin(0.1*t)
    # 生成一个多项式运动模型的 y 方向数据
    ty = 15-12*np.cos(0.15*t)
    return np.array([tx, ty])

# 生成高斯分布随机数的函数
def gaussian_distribution_generator(var):
    return np.random.normal(loc=0.0, scale=var)

def pos_predict(true_trajectory):
    sigma_x_meas = 0.1
    sigma_y_meas = 0.1
    sigma_x_proc = 0.01
    sigma_y_proc = 0.01
    kf = KalmanFilter(dim_x=4, dim_z=2)  # 增加速度状态
    kf.x = np.array([[true_trajectory[0][0]], [0], [true_trajectory[0][1]], [0]])  # 初始化位置和速度
    kf.P *= 1
    kf.F = np.array([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]])  # 考虑速度
    kf.H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])  # 测量矩阵
    kf.B = None
    kf.R = np.diag([sigma_x_meas**2, sigma_y_meas**2])
    kf.Q = np.diag([sigma_x_proc**2, sigma_y_proc**2, 0.01, 0.01])  # 增加速度的过程噪声
    estimated_positions = []
    for z in true_trajectory[1:]:
        # 计算两个连续时间步之间的位置差，得到当前速度
        # velocity = (z - (kf.x[0],kf.x[2])).reshape(-1, 1)
        # 进行预测
        kf.predict()
        # 执行更新
        kf.update(z)
        # 存储估计位置
        estimated_positions.append((kf.x[0],kf.x[2]))
    # 进行预测
    kf.predict()
    # 存储估计位置
    estimated_positions.append((kf.x[0],kf.x[2]))
    return estimated_positions

# # 生成真实轨迹数据
# true_trajectory = [target_motion(i) for i in range(50)]
# # 将真实值和估计值可视化为散点图
# true_x_positions = [pos[0] for pos in true_trajectory]
# true_y_positions = [pos[1] for pos in true_trajectory]
# estimated_positions = pos_predict(true_trajectory)
# estimated_x_positions = [estimated_positions[-1][0] ]#for est_pos in estimated_positions
# estimated_y_positions = [estimated_positions[-1][1] ]#for est_pos in estimated_positions

# plt.figure()
# for i in range(len(true_trajectory)-1):
#     label = "真实轨迹"  if i==0 else None
#     plt.plot([true_trajectory[i][0], true_trajectory[i + 1][0]], [true_trajectory[i][1], true_trajectory[i + 1][1]], color='green',linewidth=1.5, marker='o',label = label) 
#     label1 = "估计位置" if i==0 else None
#     plt.plot(estimated_positions[i][0],estimated_positions[i][1], 'ro',markersize = 5,label = label1)
# # plt.scatter(true_x_positions, true_y_positions, color='blue', label='True Positions')
# # plt.scatter(estimated_x_positions,estimated_y_positions, color='red', label='Estimated Positions')
# plt.legend()
# plt.xlim(0,30)
# plt.ylim(0,30)
# plt.xlabel('X坐标')
# plt.ylabel('Y坐标')
# plt.title('目标估计值与真实值的对比')
# plt.legend()
# plt.grid(True)
# plt.savefig('D:\新文件夹\毕业设计\目标位置估计.png', dpi=400)
# plt.show()
