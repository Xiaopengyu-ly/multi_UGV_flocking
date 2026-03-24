import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.spatial.distance import pdist, squareform
from matplotlib import rcParams, font_manager
import time
# 设置全局字体为Arial
rcParams['font.family'] = 'simsun'
# 可选：进一步细化字体设置，例如设置字体大小
rcParams['font.size'] = 10

def target_motion(t):
    # 这里是一个例子：x 方向的多项式运动模型
    tx = 17+8*np.sin(0.1*t)
    # 生成一个多项式运动模型的 y 方向数据
    ty = 17+8*np.cos(0.1*t)
    return np.array([tx, ty])
# def target_motion(t):
#     # 这里是一个例子：x 方向的多项式运动模型
#     tx = 20+t/60#8*np.sin(0.1*t)
#     # 生成一个多项式运动模型的 y 方向数据
#     ty = 5+2*t/30#+6*np.cos(0.1*t)
#     return np.array([tx, ty])
def obstacle_repulsion_cost(distance_squared):
    # 根据距离平方计算排斥成本，这里为正态函数类型的人工势场
    # if distance_squared <= 2:
    #     return 2000
    # else:
    # mu = 0 # 均值
    # sigma = 1.0 # 标准差
    # repulsion_cost = 3000 * (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((distance_squared - mu) / sigma) ** 2)
    repulsion_cost = 1/((distance_squared-0.2)**2) 
    return repulsion_cost 
def func_UGV_avoid(distance, desired_dis):
    return distance + desired_dis**2/(distance+0.000001) - desired_dis*2

#人工势场
desired_distance = 3  # 正方形边长的一半
target_distance = 2.12
attractive_force_constant = 0  # 吸引力系数
target_repulsive_constant = 1.0
repulsive_force_constant = 1  # 排斥力系数
# saturation_limit = 1.0  # 势场力限幅
def artificial_potential_field(agent_positions,target_pos,obstacle_coords,num_agents):
    # Initialize arrays for attractive and repulsive forces
    attractive_forces = np.zeros_like(agent_positions, dtype=float)
    repulsive_forces = np.zeros_like(agent_positions, dtype=float)
    # Calculate forces for each agent
    for i in range(num_agents):
        target_diff = agent_positions[i] - target_pos
        norm_distance = np.linalg.norm(target_diff)
        target_direction = target_diff / (norm_distance**2+0.00001)
        attractive_forces[i] = -attractive_force_constant * target_direction
        # Calculate repulsive force from the target position
        repulsive_forces[i] += target_direction * target_repulsive_constant * (desired_distance - norm_distance)
        # Calculate repulsive forces from neighboring agents
        for obs in obstacle_coords:
            diff = agent_positions[i] - obs
            distance = np.linalg.norm(diff)
            if distance < 12:
                direction = diff / (distance+0.00001)
                force_mag = 80*obstacle_repulsion_cost(distance)
                repulsive_forces[i] += direction * force_mag
        for j in range(num_agents):
            if i != j:
                diff = agent_positions[i] - agent_positions[j] + [0.000001,0.000001]
                distance = np.linalg.norm(diff)
                if distance < desired_distance * 2:
                    direction = diff / (distance+0.00001)
                    force_mag = repulsive_force_constant * func_UGV_avoid(distance, desired_distance)
                    repulsive_forces[i] += direction * force_mag
                    repulsive_forces[j] -= direction * force_mag   
    # Return the sum of attractive and repulsive forces
    # print(attractive_forces + repulsive_forces)
    return saturate(repulsive_forces,saturation_limit = 0.7)
def saturate(control_force,saturation_limit):
    control_force_norm = np.linalg.norm(control_force, axis=1)
    scale = np.minimum(1.0, saturation_limit /(control_force_norm+0.0001))
    return control_force * scale[:, np.newaxis]

kp = 0.7  # 比例增益
ki = 0.001  # 积分增益
kd = -0.08  # 微分增益
error_integral = np.zeros(2)  # 积分误差
previous_error = np.zeros(2)  # 上一时刻的误差，用于计算微分
def swarm_controller(agent_positions, desired_positions, dt):
    global error_integral, previous_error
    # 当前误差
    error = desired_positions - agent_positions
    # 计算微分项
    derivative_of_error = (error - previous_error) / dt
    # 更新积分误差（考虑防止积分饱和的措施，比如限幅）
    error_sum = np.sum(error, axis=0)
    error_integral += error_sum * dt  # 注意：实际应用中可能需要积分限幅以避免积分饱和问题
    # PID 控制律
    control_force = kp * error + ki * error_integral + kd * derivative_of_error
    # 饱和处理，限制输出力的范围，防止过大控制输入
    control_force = saturate(control_force, 1)
    # 更新上一时刻的误差以供下一次迭代计算微分时使用
    previous_error = error
    return control_force

def update_agent_positions(agent_positions, forces, dt=0.1, damping=0.2):
    velocities = forces / damping
    new_positions = agent_positions + velocities * dt
    return new_positions

def agents_flocking(agents_positions,target_pos,obstacle_coords,num_agents):
    forces = artificial_potential_field(agents_positions,target_pos,obstacle_coords,num_agents)
    desired_positions = np.tile(target_pos, (num_agents, 1))
    control_forces = swarm_controller(agents_positions, desired_positions, dt=0.1)
    forces += control_forces
    forces = saturate(forces,1.0)
    agents_positions = update_agent_positions(agents_positions, forces)
    return agents_positions


def calculate_min_distances(positions):
    """
    计算给定智能体位置矩阵中所有智能体对之间的最小距离及对应索引。
    参数:
    positions - 智能体位置的二维数组，其中每行代表一个智能体的位置。 
    返回:
    min_distances - 每个智能体到其他智能体的最小距离列表。
    closest_pairs - 对应的最近智能体对的索引列表，格式为[(agent_i, closest_to_i)]。
    """
    n_agents = len(positions)
    min_distances = [np.inf] * n_agents
    closest_pairs = [None] * n_agents
    
    for i in range(n_agents):
        for j in range(i + 1, n_agents):  # 避免重复计算和自我比较
            dist = np.linalg.norm(positions[i] - positions[j])
            if dist < min_distances[i]:
                min_distances[i] = dist
                closest_pairs[i] = (i, j)
            if dist < min_distances[j]:  # 检查对称情况，尽管这在对称矩阵中是多余的
                min_distances[j] = dist
                closest_pairs[j] = (j, i)      
    return min_distances, closest_pairs

def calculate_obstacles_distances(positions,obstacle_coords):
    min_obs_distances = np.array([[np.inf],[np.inf],[np.inf],[np.inf]])
    for i in range(num_agents):
        for obs in obstacle_coords:
            diff = positions[i] - obs
            distance = np.linalg.norm(diff)
            if distance <min_obs_distances[i]:
                min_obs_distances[i] = distance
    return min_obs_distances

# # 初始化智能体
# initial_positions = np.array([[15, 25],[15, 18],[25, 25],[20, 15]])#[25, 10],[8, 25],[25, 25],[8, 10]
# # initial_positions = np.array([[15, 25],[15, 18]])

# obstacles = [(10, 10), (15, 20),(20,20), (25, 20),(12,24),(25,23),(14,15),(16,13)]
# obstacle_coords = [np.array(obstacle) for obstacle in obstacles]

# # initial_positions = np.vstack((initial_positions, initial_positions_0[2]))
# # 参数设置
# num_agents = len(initial_positions)
# # target_pos = np.array([0, 0])  # 目标点位置（原点）
# agent_size = 0.5  # 智能体大小（用于标记大小）
# # fig, (ax, ax_distances) = plt.subplots(2, 1, figsize=(10, 8))
# fig, ax = plt.subplots(figsize = (6,6))
# agents, = ax.plot([], [], 'bo', markersize=3)
# target_plot, = ax.plot([], [], 'go', markersize=5)
# obs_plot, = ax.plot([], [], 'wo', markersize=12, markeredgecolor='black')
# # for pos in initial_positions:
# #     ax.plot(pos[0], pos[1], 'bo', markersize=3)
# agent_positions = [[],[],[],[]]
# target_positions = []
# # 新增：初始化距离图
# distances_over_time = [[] for _ in range(len(initial_positions))]  # 存储每个智能体到目标的距离
# time_points = []  # 存储时间点
# time_points1 = []
# min_distances_over_time = []
# closest_pairs_over_time = []
# min_obs_distance_over_time = []
# # force_plot, = ax.quiver(initial_positions[0, 0], initial_positions[0, 1], forces[0, 0], forces[0, 1], color='red', scale=100)

# def init():
#     agents.set_data([], [])
#     target_plot.set_data([], [])
#     obs_plot.set_data([], [])
#     return agents,
# # def animate(i):
# for i in range(260):
#     # global initial_positions, obstacle_coords
#     num_agents = len(initial_positions)
#     # if i % 100 == 0:
#     #     num_agents+=1
#     #     initial_positions = initial_positions+initial_positions_0[1]
#     target_pos = target_motion(0.2*i)
#     # ax.plot(target_pos[0], target_pos[1], 'go', markersize=5)
#     # Update agent position based on the calculated forces
#     initial_positions = agents_flocking(initial_positions,target_pos, obstacle_coords, num_agents)

#     # 计算并记录每对智能体间的最小距离
#     min_dists, close_pairs = calculate_min_distances(initial_positions)
#     min_obs_dists = calculate_obstacles_distances(initial_positions,obstacle_coords)
#     # print(close_pairs)
#     if i%4 == 0:
#         min_distances_over_time.append(min_dists)
#         closest_pairs_over_time.append(close_pairs)
#         min_obs_distance_over_time.append(min_obs_dists)
#         # 计算并存储每个智能体到目标的欧式距离
#         for idx, pos in enumerate(initial_positions):
#             dist = np.linalg.norm(pos - target_pos)
#             distances_over_time[idx].append(dist)
#         time_points1.append(i) 
    
#     # # 更新距离图
#     time_points.append(i)  # 假定时间间隔对应的时间步长
#     for j in range(num_agents):
#         agent_positions[j].append([initial_positions[j, 0], initial_positions[j, 1]])
#     target_positions.append([target_pos[0], target_pos[1]])
#     # # Update the position of the agents and the target
#     # agents.set_data(initial_positions[:, 0], initial_positions[:, 1])
#     # target_plot.set_data(target_pos[0], target_pos[1])
#     # obsx=[]
#     # obsy=[]
#     # for obs in obstacle_coords:
#     #     obsx.append(obs[0])
#     #     obsy.append(obs[1])
#     # obs_plot.set_data(obsx, obsy)
#     # return agents, target_plot,obs_plot
# for obs in obstacle_coords:
#     label = "障碍物"  if obs[0] == 10 else None
#     ax.plot(obs[0], obs[1], 'wo', markersize=12, markeredgecolor='black',label=label)    
# for i in range(4):
#     for j in range(len(agent_positions[i])-1):
#         label = "无人车轨迹" if j == 0 and i == 0 else None
#         ax.plot([agent_positions[i][j][0], agent_positions[i][j+1][0]], [agent_positions[i][j][1], agent_positions[i][j+1][1]], color='blue', alpha=0.3,linewidth=0.7,label = label)
#         if j==50 or j == 100 or j==150 or j==200 or j==250:
#             ax.plot(agent_positions[i][j][0], agent_positions[i][j][1], 'bo', markersize=3)
# for i in range(len(target_positions)-1):
#     label = "目标轨迹" if i == 0 else None
#     ax.plot([target_positions[i][0], target_positions[i + 1][0]], [target_positions[i][1], target_positions[i + 1][1]], color='green', alpha=0.5,linewidth=1,label = label)
#     if i==50 or i == 100 or i==150 or i==200 or i==250:
#         ax.plot(target_positions[i][0],target_positions[i][1],'go',markersize=5)
#         ax.annotate(f"t = {i}", (target_positions[i][0],target_positions[i][1]), textcoords="offset points", xytext=(0,-30), ha='center',fontname='Times New Roman',fontsize = 8,weight='bold')
# ax.legend()
# # # ax.set_title('采用PI控制器时目标与无人车的轨迹')
# # # ax.set_title('目标合围时目标与无人车的轨迹')
# ax.set_xlim(5,27)#min(0, np.min(initial_positions[:, 0]) - 2), max(30, np.max(initial_positions[:, 0]) + 2))
# ax.set_ylim(5,27)#min(0, np.min(initial_positions[:, 1]) - 2), max(30, np.max(initial_positions[:, 1]) + 2))
# ax.set_xlabel('X坐标')
# ax.set_ylabel('Y坐标')
# # ani = FuncAnimation(fig, animate, frames=range(1000), init_func=init, interval=50, blit=True)
# plt.savefig('D:\新文件夹\毕业设计\更好的合围轨迹.png', dpi=400)
# plt.show()
# for idx, dist_list in enumerate(distances_over_time):
#     markers = ['o','v','.','x']
#     plt.plot(time_points1, dist_list, marker = markers[idx],markersize = 4,label=f"无人车 {idx+1}", alpha=0.5,linewidth=1)
# plt.legend()
# plt.xlabel('时间')
# plt.ylabel('距离')
# # plt.title('采用PI控制器时到目标距离变化曲线')
# plt.savefig('D:\新文件夹\毕业设计\更好的距离曲线.png', dpi=400)
# plt.show()
# min_distances_over_time_T = [[],[],[],[]]
# for i in range(len(min_distances_over_time)):
#     for j in range(4):
#         min_distances_over_time_T[j].append(min_distances_over_time[i][j])
# for i in range(4):
#     markers = ['o','v','.','x']
#     plt.plot(time_points1, min_distances_over_time_T[i], marker = markers[i],markersize = 4, label=f"无人车 {i+1}", alpha=0.5,linewidth=1)
# plt.legend()
# plt.xlabel('时间')
# plt.ylabel('距离')
# # plt.title('采用PI控制器时到其他无人车的最近距离变化曲线')
# plt.savefig('D:\新文件夹\毕业设计\更好的车距曲线.png', dpi=400)#目标合围各车之间最近距离
# plt.show()
# min_obs_distance_over_time_T = [[],[],[],[]]
# for i in range(len(min_obs_distance_over_time)):
#     for j in range(4):
#         min_obs_distance_over_time_T[j].append(min_obs_distance_over_time[i][j])
# for i in range(4):
#     markers = ['o','v','.','x']
#     plt.plot(time_points1, min_obs_distance_over_time_T[i], marker = markers[i],markersize = 4, label=f"无人车 {i+1}", alpha=0.5,linewidth=1)
# plt.legend()
# plt.xlabel('时间')
# plt.ylabel('距离')
# # plt.title('采用PI控制器时到障碍物的最近距离变化曲线')
# plt.savefig('D:\新文件夹\毕业设计\更好的障碍距离曲线.png', dpi=400)#目标合围各车离障碍物最近距离
# plt.show()