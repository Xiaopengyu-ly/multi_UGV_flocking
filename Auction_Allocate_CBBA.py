import numpy as np
import threading
import time
import copy
import matplotlib.pyplot as plt
import route_planning as rtplan
import motive_follow as mflw
# # 设置 Matplotlib 为非交互模式
# matplotlib.use('TkAgg')
# 定义目标的运动模型函数
def target_motion(t):
    # 这里是一个例子：x 方向的多项式运动模型
    tx = 15+8*np.sin(0.1*t)
    # 生成一个多项式运动模型的 y 方向数据
    ty = 15+6*np.sin(0.1*t)
    return np.array([tx, ty])

class AgentThread(threading.Thread):
    def __init__(self, agent, shared_winbids, lock, max_iterations=100):
        super().__init__()
        self.agent = agent
        self.shared_winbids = shared_winbids
        self.lock  = lock
        # self.condition = condition
        self.max_iterations = max_iterations
        self.consensus_reached = False
    def run(self):
        while True:
            with self.lock:
                # 等待条件满足
                # self.condition.wait()
                #执行CBBA（分布式多任务拍卖分配）
                if self.agent.alc == [0]:
                    h = [0]
                    self.agent.winbid = [max(x) for x in zip(self.shared_winbids[0], self.shared_winbids[1],self.shared_winbids[2],self.shared_winbids[3])]
                    for i in range(num_tasks):
                        h[i] = int(self.agent.cal_bid(i) >= self.agent.winbid[self.agent.id][i])
                    if not h == [0]:
                        Jh = [0]
                        for i in range(num_tasks):
                            Jh[i] = h[i] *self.agent.cal_bid(i)
                        jm = np.argmax(Jh)
                        self.agent.alc[jm] = 1
                        self.agent.winbid[self.agent.id][jm] = h[jm] * self.agent.cal_bid(jm)
                j_wm = np.argmax([self.agent.winbid[ag.id][jm] for ag in agents])
                if not j_wm == self.agent.id:
                    self.agent.alc[jm] = 0
                # print(self.agent.id ,"think that",self.agent.winbid,"task",self.agent.alc)#shared_winbids[thRead][aGent][Task] 
                # 唤醒下一个线程
                # self.condition.notify()
            # with self.lock:
            #     self.shared_winbids = copy.deepcopy([ag.winbid for ag in agents])
            #     # 检查是否每一行的值都相同
            #     all_same = all(row == self.shared_winbids[0] for row in self.shared_winbids)
            #     if not all_same:
            #         # print(self.shared_winbids)
            #         self.consensus_reached = False
            #     else:
            #         if self.consensus_reached == False:
            #             self.consensus_reached = True
                        # print(self.agent.id ,"think that",self.agent.winbid,"task",self.agent.alc)
                        # print("Consensus Completed")

class Agent:
    def __init__(self, id, car_pos, obstacles):
        self.id = id
        self.alc = [0]
        self.winbid = [
            [0],
            [0],
            [0],
            [0]
        ]
        self.car_pos = car_pos
        self.capture_cost = 10000
        self.obs_Inf_range = 10
        self.infMap = rtplan.influence_Map(obstacles,self.obs_Inf_range)
        self.obstacles = [np.array(obstacle) for obstacle in obstacles]
        self.radar_range = 12 # Maximum radar detection range
        self.radar_angle = np.radians(360)  # Radar field of view angle
        self.epsilon = 0.8  # Distance threshold to sense obstacle
        self.num_radar_samples = 50 
        angle_min = -self.radar_angle / 2
        angle_max = self.radar_angle / 2
        self.angles = np.linspace(angle_min, angle_max, num=self.num_radar_samples)
        self.path = []
    def motive_follow(self,target_pos,mem_target):
        #执行目标动态追踪
        self.car_pos,self.capture_cost = mflw.UGV_swarm_follow(self.car_pos,target_pos,mem_target,self.obstacles,self.angles,self.radar_range,self.num_radar_samples,self.infMap)
        self.shared_winbids = copy.deepcopy([ag.winbid for ag in agents])
        self.winbid = [max(x) for x in zip(shared_winbids[0], shared_winbids[1],shared_winbids[2],shared_winbids[3])]
        self.winbid[self.id][0] = 1000-self.capture_cost
        return self.capture_cost

    def cal_bid(self,task):
        if task == 0 :
            return self.winbid[self.id][0]
        return 0

def follow_thread():
    # fig, ax = plt.subplots()
    # ax.set_title("2D Simulation Environment with Car and Radar Obstacle Avoidance")
    iteration = 0
    mem_target = []
    while iteration <= 100:
        time.sleep(0.1)
        # print("Time is",iteration,"iter")
        # ax.cla()
        target_pos = target_motion(iteration)
        # print("target at",target_pos)
        # ax.plot(target_pos[0], target_pos[1], 'go', markersize=3)
        for agent in agents:
            cap_cost = agent.motive_follow(target_pos,mem_target)
            print(agent.id ,"think that",agent.winbid)#"task",agent.alc
        task_form = copy.deepcopy([ag.alc for ag in agents])
        print("Now", task_form ,".")
            # if cap_cost == 999:
            #     print("Car",agent.id,"Position is",agent.car_pos,"Target is too far")
            # elif cap_cost == 1000:
            #     print("Car",agent.id,"Position is",agent.car_pos,"Cant detect Target")
            # else:
            #     print("Car",agent.id,"Position is",agent.car_pos,"Catch cost is",cap_cost)
            # print(agent.winbid)
        # plt.draw()
        # plt.pause(0.001)  # 暂停一小段时间，以便图形更新
        iteration += 2
    # plt.show()  # 在这个线程中显示图形
    

map_size = (50, 50)  # Map size (arbitrary units, assume meters)
car_pos = np.array([[25, 10],[30, 25],[18, 23],[10, 20]])
target_pos = target_motion(14)  # Initial target position
obstacles = [(10, 10), (15, 20),(20,20), (25, 20),(12,24),(25,23),(14,15),(16,13)]  # Example obstacle positions
# obstacle_coords = [np.array(obstacle) for obstacle in obstacles]
# mem_target = []
# true_pos = []
num_tasks = 1
num_agents = 4
agents = [Agent(i, car_pos[i], obstacles) for i in range(num_agents)]

# Create a shared winbids list and a lock for thread synchronization
shared_winbids = copy.deepcopy([ag.winbid for ag in agents])
# 创建一个条件变量
# condition = threading.Condition(lock)
# 创建一个互斥锁
lock = threading.Lock()
agent_threads = [AgentThread(ag, shared_winbids,lock) for ag in agents]
agent_threads.append(threading.Thread(target=follow_thread))
for thread in agent_threads:
    thread.start()
for thread in agent_threads:
    time.sleep(0.1)
    thread.join()
