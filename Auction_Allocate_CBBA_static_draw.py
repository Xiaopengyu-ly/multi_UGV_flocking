import numpy as np
import random
import time
import motive_follow as mflw
import route_planning as rtplan
from matplotlib.animation import FuncAnimation
import matplotlib.pyplot as plt
import flocking_control as flctrl
import path_fitting as pfit
class Agent:
    def __init__(self, id, car_pos, obstacles, communication_matrix):
        self.id = id
        self.bid_matrix = [[900, 10, 15],
                        [1, 7, 20],
                        [950, 8, 16],
                        [935, 9, 12]]
        self.bid = self.cal_bid()
        self.assignment = None
        self.havetasklist = []
        self.received_bids = {}
        self.communication_matrix = communication_matrix
        self.all_agent_pos = [[],[],[],[]]
        self.car_pos = car_pos
        self.all_agent_pos[self.id] = self.car_pos
        self.myleader = None

        self.target_pos = np.array([-1, -1])
        self.mem_target = []
        self.memory_path = []
        
        self.applying_broadcast_targetpos = []
        self.broadcast_target_pos = []

        self.capture_cost = 1000
        self.obs_Inf_range = 10
        self.infMap = rtplan.influence_Map(obstacles,self.obs_Inf_range)
        self.obstacles = [np.array(obstacle) for obstacle in obstacles]
        # for i in range(4):
        #     if not self.all_agent_pos[i] == [] and not i == self.id:
        #         self.obstacles.append(np.array(np.round(self.all_agent_pos[i]).astype(int)))
        self.radar_range = 12 # Maximum radar detection range
        self.radar_angle = np.radians(360)  # Radar field of view angle
        self.epsilon = 0.6  # Distance threshold to sense obstacle
        self.num_radar_samples = 10
        angle_min = -self.radar_angle / 2
        angle_max = self.radar_angle / 2
        self.angles = np.linspace(angle_min, angle_max, num=self.num_radar_samples)
        self.path = []
    def cal_bid(self):
        return self.bid_matrix[self.id][0]
    def motive_follow(self,target_pos,mem_target,ax):
        #执行目标动态追踪
        self.target_pos = target_pos
        if np.linalg.norm(self.car_pos - self.target_pos) <= 1:
            self.capture_cost = 0
            self.applying_broadcast_targetpos = tuple(self.target_pos)
        else:
            self.car_pos , self.capture_cost , self.memory_path , self.mem_target , self.applying_broadcast_targetpos = \
                mflw.UGV_swarm_follow(self.car_pos,self.target_pos,self.mem_target,self.obstacles,self.angles,self.radar_range,self.num_radar_samples,self.infMap,self.memory_path,ax)#,ax
            if (self.capture_cost == 998 or self.capture_cost == 999 or self.capture_cost == 1000) and not self.broadcast_target_pos == []:
                self.mem_target = self.broadcast_target_pos
                # print(f"the car {self.id} is using broadcast pos {self.broadcast_target_pos}")
                self.car_pos , self.capture_cost , self.memory_path , self.mem_target , self.applying_broadcast_targetpos = \
                    mflw.UGV_distant_follow(self.car_pos,self.target_pos,self.mem_target,self.obstacles,self.angles,self.radar_range,self.num_radar_samples,self.infMap,self.memory_path,ax)
            elif self.capture_cost == 997 and not self.broadcast_target_pos == []:
                self.mem_target = self.broadcast_target_pos
                # print(f"the car {self.id} is using broadcast pos {self.broadcast_target_pos}")
        self.bid = 1000-self.capture_cost
        return self.capture_cost , self.applying_broadcast_targetpos
    def change_communicate_mat(self,new_mat):
        self.communication_matrix = new_mat
    def can_communicate_with(self, other_agent_id):
        return self.communication_matrix[other_agent_id] == 1
    def receive_bid(self, sender_id, bid):
        self.received_bids[sender_id] = bid
    def initial_agent(self):
        self.bid = self.cal_bid()
        self.assignment = None
        self.havetasklist = []
        self.received_bids = {}

def cbba_distributed(agents):
    # Initialize bids and assignments
    for agent in agents:
        agent.assignment = False
    # CBBA iterations
    for agent in agents:
        for other_agent in agents:
            if other_agent != agent and agent.can_communicate_with(other_agent.id):
                other_agent.receive_bid(agent.id, agent.bid)
        # print(f"Agent {agent.id} bid: {agent.bid}")
        # print(f"Agent assignment:{agent.assignment}")
    # Determine winner
    for agent in agents:
        if agent.assignment == False: 
            #jm=0只有一个任务省略
            if agent.bid >= max(agent.received_bids.values()) and agent.bid > 10:
                agent.assignment = True
                for anagent in agents:
                    anagent.havetasklist.append(agent.id)    
    # Update bids
    for agent in agents:
        if any(agent.havetasklist)==True and agent.id == agent.havetasklist[0] :#条件混乱导致问题
            agent.assignment = True
        else:
            agent.assignment = False
        agent.havetasklist = []
    for agent in agents:
        if agent.assignment:
            return agent.id
    for agent in agents:
        return agent.myleader
     
# Define communication matrix
communication_matrix = [[1, 1, 1, 1],
                        [1, 1, 1, 1],
                        [1, 1, 1, 1],
                        [1, 1, 1, 1]]
map_size = (30, 30)  # Map size (arbitrary units, assume meters)
car_pos = np.array([[8, 15],[8, 25],[25, 25],[8, 10]])
target_pos = mflw.target_motion(14)  # Initial target position
obstacles = [(10, 10),(15,20), (20,20), (25, 20),(12,24),(25,23),(14,15),(16,13)]  # Example obstacle positions
#[(11, 15), (5, 46), (24, 33), (28, 41), (33, 45), (35, 2), (10, 49), (19, 12), (13, 45), (43, 36), (33, 36), (49, 9), (36, 33), (12, 37), (10, 22), (9, 47), (30, 35), (30, 49), (16, 38), (1, 7), (4, 26), (1, 8), (4, 27), (8, 20), (3, 26), (43, 22), (27, 10), (33, 5), (25, 36), (14, 6), (38, 32), (41, 48), (20, 38), (11, 14), (17, 11), (33, 26), (30, 32)]
obstacle_coords = [np.array(obstacle) for obstacle in obstacles]
# Initialize agents with communication matrix
num_tasks = 1
num_agents = 4
agents = [Agent(i,car_pos[i],obstacles,communication_matrix[i]) for i in range(num_agents)]
mem_target = []
frames_car = [[],[],[],[]]
frames_dist = [[],[],[],[]]
frames_car_bid = [[],[],[],[]]
frames_target = []
frames_leader = []
# # Create distance subplot
# fig,(ax,ax1,ax2,ax3,ax4) = plt.subplots(5,1)
# # 调整子图间距
# fig.subplots_adjust(hspace=0.5)
fig,ax = plt.subplots()


# Run CBBA for distributed task assignment
leader = 3
initial_positions = car_pos
flocking_start = False
swarm_leading_start = False
need_break = False
for agent in agents:
    agent.myleader = leader

for frame in range(76):
    # time.sleep(0.01)
    # global car_pos,mem_target,leader,obstacles,obstacle_coords,initial_positions,flocking_start,swarm_leading_start,need_break
    target_pos = mflw.target_motion(2*frame)
    ax.cla()
    target_enclosed = 0
    isenclosed = 0
    for agent in agents:
        initial_positions[agent.id] = agent.car_pos
        target_diff = agent.car_pos - target_pos
        norm_distance = np.linalg.norm(target_diff)
        if norm_distance < 2:
            flocking_start = True
            # print('flocking_start')
            target_enclosed += 1
            if norm_distance > 0.7:
                isenclosed += 1
    isenclosed = np.linalg.norm(sum(initial_positions)//4-target_pos) <= 1
    if flocking_start == True and target_enclosed == 4:
        target_pos = target_pos  
        if isenclosed == 4:
            need_break = True
    else:
        target_pos = mflw.target_motion(2*frame)
    if flocking_start == True:
        initial_positions = flctrl.agents_flocking(initial_positions,target_pos,obstacle_coords,num_agents)
        # for agent in agents:
        #     for other_agent in agents:
        #         if other_agent != agent and agent.can_communicate_with(other_agent.id):
        #             agent.all_agent_pos[other_agent.id] = other_agent.car_pos
        for agent in agents:
            # initial_positions = flctrl.agents_flocking(agent.all_agent_pos,target_pos,obstacle_coords,num_agents)
            agent.car_pos = initial_positions[agent.id]
            # agent.car_pos = agent.car_pos
            # ax.plot(agent.car_pos[0],agent.car_pos[1],'ro', markersize=3)      
    else:
        for agent in agents:
            cap_cost ,apply_broadcast_pos= agent.motive_follow(target_pos,mem_target,ax)
            if not apply_broadcast_pos == []:
                for other_agent in agents:
                    if other_agent != agent and agent.can_communicate_with(other_agent.id):
                        other_agent.broadcast_target_pos = apply_broadcast_pos
            # if agent.id == leader:
            #     ax.plot(agent.car_pos[0], agent.car_pos[1], 'ro', markersize=8,label = "领导者")
            # else:
            #     ax.plot(agent.car_pos[0], agent.car_pos[1], 'ro', markersize=3)
            frames_car[agent.id].append(agent.car_pos)
    mem_target = target_pos
    # leader = cbba_distributed(agents)
    for agent in agents:
        agent.myleader = leader
    # print(f"Agent {leader} becomes the leader")
    for agent in agents:
        if agent.id == leader:
            agent.change_communicate_mat([1,1,1,1])
        else:
            new_mat = [0,0,0,0]
            new_mat = [1 if i == agent.id or i == leader else 0 for i in range(num_agents)]
            agent.change_communicate_mat(new_mat)
            # if agent.id + 1  <= num_agents:
            #     new_mat = [0,0,0,0]
            #     new_mat = [1 if i == agent.id or i == agent.id + 1 else 0 for i in range(num_agents)]
            #     agent.change_communicate_mat(new_mat)
            # else:
            #     new_mat = [0,0,0,0]
            #     new_mat = [1 if i == agent.id or i == 0 else 0 for i in range(num_agents)]
            #     agent.change_communicate_mat(new_mat)
    frames_leader.append(leader)
    for agent in agents:
        frames_car[agent.id].append(agent.car_pos)
        frames_dist[agent.id].append(np.sqrt((agent.car_pos[0]-target_pos[0])**2+(agent.car_pos[1]-target_pos[1])**2))
        frames_car_bid[agent.id].append(agent.bid)
    frames_target.append(target_pos)
    if need_break:
        print(frame)
        break


# t = [i for i in range(frame+1)]

# ax.plot(t,frames_leader)
# ax.set_ylim(-1,4)
# ax.set_yticks([0, 1, 2, 3])
# ax.set_ylabel('领导者')
# # ax.set_title('基于分布式竞价策略的领导者选取')

# ax1.plot(t,frames_car_bid[0])
# ax1.set_ylim(900,1050)
# ax1.set_yticks([900, 1000])
# ax1.set_yticklabels([100, 0])
# ax1.set_ylabel('无人车0\n路径成本')
# # ax1.plot(t,frames_dist[0])
# # ax1.set_ylim(0,15)
# # ax1.set_ylabel('无人车0\n目标距离')

# ax2.plot(t,frames_car_bid[1])
# ax2.set_ylim(900,1050)
# ax2.set_yticks([900, 1000])
# ax2.set_yticklabels([100, 0])
# ax2.set_ylabel('无人车1\n路径成本')
# # ax2.plot(t,frames_dist[1])
# # ax2.set_ylim(0,15)
# # ax2.set_ylabel('无人车1\n目标距离')

# ax3.plot(t,frames_car_bid[2])
# ax3.set_ylim(900,1050)
# ax3.set_yticks([900, 1000])
# ax3.set_yticklabels([100, 0])
# ax3.set_ylabel('无人车2\n路径成本')
# # ax3.plot(t,frames_dist[2])
# # ax3.set_ylim(0,15)
# # ax3.set_ylabel('无人车2\n目标距离')

# ax4.plot(t,frames_car_bid[3])
# ax4.set_ylim(900,1050)
# ax4.set_yticks([900, 1000])
# ax4.set_yticklabels([100, 0])
# ax4.set_ylabel('无人车3\n路径成本')
# # ax4.plot(t,frames_dist[3])
# # ax4.set_ylim(0,15)
# # ax4.set_ylabel('无人车3\n目标距离')

# ax4.set_xlabel('时间')
# plt.savefig('D:\新文件夹\毕业设计\分布式竞价领导者选取.png', dpi=400)

# # plt.savefig('D:\新文件夹\毕业设计\协同跟踪时各无人车到目标距离.png', dpi=400)
# plt.show()


for obs in obstacles:
    label = "障碍物"  if obs[0] == 10 else None
    plt.plot(obs[0], obs[1], 'wo', markersize=15, markeredgecolor='black',label=label)  
for i in range(4):
    if i == leader:
        ax.plot(agents[i].car_pos[0], agents[i].car_pos[1], 'ro', markersize=8,label = "领导者")
    for j in range(0,len(frames_car[i])-1):#16
        if ((frames_car[i][j+1][0]-frames_car[i][j][0])**2 +(frames_car[i][j+1][1]-frames_car[i][j][1])**2) > 5:
            continue
        else:
            label = "无人车轨迹" if i == 0 and j == len(frames_car[i])-2 else None
            ax.plot([frames_car[i][j][0], frames_car[i][j+1][0]], [frames_car[i][j][1], frames_car[i][j+1][1]], color='black', alpha=0.5,linewidth=1.0,label = label)
for agent in agents:
    ax.plot(agent.car_pos[0], agent.car_pos[1], 'ko', markersize=3)
for i in range(0,len(frames_target)-1):
    label = "目标位置" if i == len(frames_target)-2 else None
    ax.plot([frames_target[i][0], frames_target[i + 1][0]], [frames_target[i][1], frames_target[i + 1][1]], color='green', alpha=0.5,linewidth=2.5,label = label)
ax.plot(target_pos[0], target_pos[1], 'go', markersize=5)
ax.legend()
# ax.set_title(f"领导者竞价选取下的目标合围 t = {frame}")
# ax.set_title(f"多车协同追踪与目标合围 t = {frame}")
ax.set_xlim(0, map_size[0])#(8,27)
ax.set_ylim(0, map_size[1])
ax.set_aspect('equal', adjustable='box')
ax.set_xlabel('X坐标')
ax.set_ylabel('Y坐标')
plt.savefig(f'D:\新文件夹\毕业设计\领导者竞价选取t={frame}.png', dpi=400)
plt.show()
