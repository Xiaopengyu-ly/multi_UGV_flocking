import random
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import route_planning as rtplan
import path_fitting as pfit
# grid_map = np.zeros((30,30))
import heapq
from matplotlib import rcParams
# 设置全局字体为Arial
rcParams['font.family'] = 'simsun'

# 可选：进一步细化字体设置，例如设置字体大小
rcParams['font.size'] = 10
def generate_initial_population(size, path_length):
    """生成初始种群"""
    population = [random.sample(range(path_length), path_length) for _ in range(size)]
    return population

def calculate_fitness(a,indice,infMap):
    # 根据排列得到新的二维数组
    rearranged_a = a[indice]
    total_cost = 0
    for i in range(a.shape[0]-1):
        goal_a = rearranged_a[i]
        goal_b = rearranged_a[i+1]
        path1,cost = rtplan.a_star_algorithm(goal_a , goal_b , obstacles,infMap)
        total_cost += len(path1)
    return total_cost

def mutate(individual, mutation_rate):
    """变异操作"""
    i = random.randint(0, len(individual) - 1)
    if random.random() < mutation_rate:
        j = random.randint(0, len(individual) - 1)
        if not i == j:
            individual[i], individual[j] = individual[j], individual[i]
    return individual

def select_top_half(population, fitnesses):
    """筛选种群中适应度最高的50%，并扩增至原始种群大小"""
    sorted_population = [x for _, x in sorted(zip(fitnesses, population), reverse=False)]
    half_size = len(population) // 2
    next_generation = sorted_population[:half_size]
    # 如果种群大小为奇数，确保一半是向下取整，最后一个个体需要决定是否加入下一代
    if len(population) % 2 != 0:
        next_generation.append(sorted_population[half_size])
    while len(next_generation) < len(population):
        next_generation.extend(next_generation)  # 扩增至原始种群大小
        next_generation = next_generation[:len(population)]  # 确保大小正确
    # random.shuffle(next_generation)  # 打乱顺序以增加多样性
    return next_generation

grid_map = np.zeros([30,30])
obstacles = [(10, 10), (15, 20),(20,20), (25, 20),(12,24),(25,23),(14,15),(16,13)]
for obs in obstacles:
    grid_map[obs[0]][obs[1]]=1
# plt.imshow(grid_map.T,cmap="gray_r")
MAP_WIDTH=grid_map.shape[0]
MAP_HEIGHT=grid_map.shape[1]
KERNEL_SIZE = np.flip(np.array([i for i in range(3, min(10, grid_map.shape[0], grid_map.shape[1]), 2)]))
for kernel_size in KERNEL_SIZE:
    pad_width = (kernel_size // 2 + 4 , kernel_size // 2 + 4)  # 对于奇数内核尺寸，无需额外增加1
    padded_grid_map = np.pad(grid_map, pad_width=pad_width, mode='constant', constant_values=1)
    kernel = np.ones((kernel_size, kernel_size))
    # ex_kernel = np.ones((kernel_size + 2, kernel_size + 2))
    obstacles_in_kernel = np.zeros_like(grid_map)
    for i in range(kernel_size // 2, padded_grid_map.shape[0] - kernel_size // 2):
        for j in range(kernel_size // 2, padded_grid_map.shape[1] - kernel_size // 2):
            if 0 <= i - kernel_size // 2 < grid_map.shape[0] and 0 <= j - kernel_size // 2 < grid_map.shape[1]:
                sub_matrix = padded_grid_map[i - kernel_size // 2 : i + kernel_size // 2 + 1,
                                            j - kernel_size // 2 : j + kernel_size // 2 + 1]
                ex_matrix = padded_grid_map[i - kernel_size // 2 -4: i + kernel_size // 2 + 5,
                                            j - kernel_size // 2 -4: j + kernel_size // 2 + 5]
                obstacles_count = np.sum(np.dot(sub_matrix.flatten(), kernel.flatten()))
                edge_contains_large_value = np.any(ex_matrix == 2) 
                obstacles_in_kernel[i - kernel_size // 2 - 4, j - kernel_size // 2 - 4] =  edge_contains_large_value+obstacles_count
                if not edge_contains_large_value and obstacles_count == 0:
                    padded_grid_map[i - kernel_size // 2 ,
                                    j - kernel_size // 2  ] = 2
                    # print(ex_matrix)
    open_areas = (obstacles_in_kernel == 0)
    candidate_points = np.argwhere(open_areas)   
    for ox, oy in candidate_points:
        grid_map[ox, oy] = 2
obstacles = set(tuple(item) for item in np.argwhere(grid_map == 1))
obs_Inf_range = 10
infMap = rtplan.influence_Map(obstacles,obs_Inf_range)
goals_row, goals_col = np.where(grid_map == 2)
goals_rows = np.array(goals_row.tolist())
goals_cols = np.array(goals_col.tolist())
# 如果需要按顺序排序并仅取前6个目标
sorted_indices = np.argsort(goals_row)  # 获取排序索引
limited_indices = sorted_indices[:] 
# 构建新的goals数组
goals = np.stack((goals_rows[limited_indices], goals_cols[limited_indices]), axis=-1)

# 假设参数
path_length = len(sorted_indices) # 路径长度
population_size = 500  # 种群大小
max_generations = 50 # 迭代次数
# mutation_rate = 0.5  # 变异率
# 假定的成本列表，实际情况中这会根据真实路径成本来设定


population = generate_initial_population(population_size, path_length)
best_cost = []
best_population = []
for generation in range(max_generations):
    # 计算当前种群的适应度
    fitnesses = [calculate_fitness(goals,individual,infMap) for individual in population]
    # print(fitnesses)
    best_cost.append(min(fitnesses))
    # 筛选并扩增下一代种群
    population = [x for _, x in sorted(zip(fitnesses, population), reverse=False)]
    # population = select_top_half(population, fitnesses)
    best_population.append(population[0])
    # print([calculate_fitness(goals,individual,infMap) for individual in population])
    
    # 对新种群进行变异
    for i in range(population_size//10 ,population_size):
        population[i] = mutate(population[i], 1)
    # print([calculate_fitness(goals,individual,infMap) for individual in population])
print(best_cost)
print(goals[best_population[-1]])
# 最终种群已准备好进行进一步分析或使用
for j in range(goals.shape[0]-1):
    goal_a = goals[best_population[-1][j]]
    goal_b = goals[best_population[-1][j+1]]
    path1,cost = rtplan.a_star_algorithm(goal_a , goal_b , obstacles,infMap)
    fited_path, num_points_on_curve = pfit.fit_all_path(path1)
    for i in range(num_points_on_curve-1):
        plt.plot([fited_path[i][0], fited_path[i + 1][0]], [fited_path[i][1], fited_path[i + 1][1]], color='green',linewidth=1.5)
    # for i in range(len(path1) - 1):
    #     label = "巡逻路径" if i == 0 and j==0 else None
    #     plt.plot([path1[i][0], path1[i + 1][0]], [path1[i][1], path1[i + 1][1]], color='green',label=label)
for obs in obstacles:
    label = "障碍物"  if obs[0] == 10 else None
    plt.plot(obs[0], obs[1], 'wo', markersize=15, markeredgecolor='black',label=label)  
patorl_point = np.array([[i, j] for i in range(grid_map.shape[0]) for j in range(grid_map.shape[1]) if grid_map[i][j] == 2])
plt.imshow(grid_map.T, cmap="gray_r", vmin=0, vmax=0)
for pp in patorl_point:
    label = "巡逻点"  if all(pp == patorl_point[0]) else None
    plt.plot(pp[0], pp[1], 'wo', markersize=5, markeredgecolor='green',label=label)  
plt.legend()
plt.xlabel('X坐标')
plt.ylabel('Y坐标')
# plt.title(f'种群数量 {population_size}, 进化代数 {max_generations} 下的最优巡逻路线')
plt.savefig(f'D:\新文件夹\毕业设计\种群数量{population_size}进化代数{max_generations}.png', dpi=400)
plt.show()
