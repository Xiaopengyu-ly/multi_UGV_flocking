import tkinter as tk
from tkinter import Tk, Canvas, ttk
from PIL import Image, ImageDraw, ImageTk
import numpy as np
import heapq
import matplotlib.pyplot as plt
from collections import defaultdict

# 假设 CELL_SIZE 表示每个格子的大小，我们简化为 1
CELL_SIZE = 1

def heuristic(a, b):
    # # 曼哈顿距离作为启发式函数
    # return abs(a[0] - b[0]) + abs(a[1] - b[1])
    ## 欧式距离
    return ((a[0] - b[0])**2 + (a[1] - b[1])**2)

class Node:
    def __init__(self, pos, parent=None, cost=0, heuristic_cost=0):
        self.pos = pos
        self.parent = parent
        self.cost = cost  # 从起点到当前节点的实际代价
        self.heuristic_cost = heuristic_cost  # 当前节点到目标节点的预估代价
    def __lt__(self, other):
        return self.total_cost() < other.total_cost()
    def total_cost(self):
        return  self.cost +  self.heuristic_cost

# 假设有一个空白的地图大小
MAP_WIDTH = 30
MAP_HEIGHT = 30
CELL_SIZE = 10
BACKGROUND_COLOR = "#FFFFFF"
OBSTACLE_COLOR = "#000000"
START_COLOR = "#000000"
GOAL_COLOR = "#009203"
PATH_COLOR = "#0F0F0F"
PATH_O_COLOR = "#000000"

def get_neighbors_without_obstacles(pos, obstacles):
    x, y = pos
    width, height = MAP_WIDTH, MAP_HEIGHT

    neighbors = [
        (x + 1, y),
        (x - 1, y),
        (x, y + 1),
        (x, y - 1),
        #扩展为8节点
        # (x + 1, y + 1),
        # (x - 1, y + 1),
        # (x + 1, y - 1),
        # (x - 1, y - 1),
    ]

    # 过滤掉位于障碍物上的邻居
    return [(nx, ny) for nx, ny in neighbors 
            if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in obstacles]

def a_star_algorithm_original(start_pos, goal_pos, obstacles):
    open_list = []
    closed_list = set()

    # Initialize the start node without repulsion cost
    start_node = Node(start_pos)
    start_node.heuristic_cost = heuristic(start_pos, goal_pos)
    heapq.heappush(open_list, (start_node.total_cost(), start_node))

    while open_list:
        _, current_node = heapq.heappop(open_list)

        # If the goal is reached, construct and return the path
        if current_node.pos == goal_pos:
            path = [current_node.pos]
            while current_node.parent is not None:
                path.append(current_node.parent.pos)
                current_node = current_node.parent
            path.reverse()
            return path

        closed_list.add(current_node.pos)

        # Get neighbors without obstacles
        neighbors = get_neighbors_without_obstacles(current_node.pos, obstacles)

        for neighbor_pos in neighbors:
            new_cost = current_node.cost + 1  # Original cost plus movement cost of 1

            # Create the neighbor node
            neighbor_node = Node(neighbor_pos, parent=current_node, cost=new_cost, 
                                heuristic_cost=heuristic(neighbor_pos, goal_pos))

            # Check if the neighbor is already in the open list or has a lower cost now
            if neighbor_pos not in closed_list and \
               ((neighbor_node not in [n[1] for n in open_list]) or 
                new_cost < neighbor_node.cost):

                # Update the neighbor's cost and add it to the open list
                neighbor_node.cost = new_cost
                heapq.heappush(open_list, (neighbor_node.total_cost(), neighbor_node))
    return []
Grid_map = np.zeros([MAP_WIDTH,MAP_HEIGHT])

# obstacles = []#[(10, 10), (15, 20),(20,20), (25, 20),(12,24),(25,23),(14,15),(16,13)]
# for obs in obstacles:
#     Grid_map[obs[0]][obs[1]]=1
Grid_map = np.array([
     [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,1,0,0,0,0,0,0,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,1,1,1,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,1,0,1,1,0,0,0,0,0,0,0,0,0,0,0],
     [0,1,1,0,0,0,1,0,0,0,0,0,0,0,0,1,0,1,1,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,1,1,0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,1,1,1,1,0,1,1,1,1,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,1,1,0,0,0,1,0,0,0,1,1,1,1,0,0,0,0,0,1,1,1,1,0,0,0,0,0,0],
     [0,0,1,1,0,0,1,1,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,0,0,0,0,0,0,1,1,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,1,1,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
     [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]]) 



class MapEditor(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("A* Pathfinding Map Editor")
        self.geometry(f"{MAP_WIDTH * CELL_SIZE}x{MAP_HEIGHT * CELL_SIZE}")

        # 创建图像缓冲区用于绘制地图
        self.map_buffer = Image.new('RGB', (MAP_WIDTH * CELL_SIZE, MAP_HEIGHT * CELL_SIZE), BACKGROUND_COLOR)
        self.draw_map = ImageDraw.Draw(self.map_buffer)
        self.tk_image = ImageTk.PhotoImage(self.map_buffer)
        # 创建Canvas，并设置事件绑定
        self.canvas = tk.Canvas(self, width=MAP_WIDTH * CELL_SIZE, height=MAP_HEIGHT * CELL_SIZE)
        self.canvas.pack()
        self.canvas.bind('<Button-1>', self.on_click)
        self.canvas.create_image(0, 0, anchor='nw', image=self.tk_image)
        # 初始化状态变量
        self.start_pos = None
        self.goal_pos = None
        self.obstacles = set()
        for gx in range(MAP_WIDTH):
            for gy in range(MAP_HEIGHT):
                #防止走到地图边界外
                if gx == 0:
                    self.obstacles.add((gx-1 , gy))  
                elif gy == 0:
                    self.obstacles.add((gx , gy-1))
                elif gx == MAP_WIDTH - 1:
                    self.obstacles.add((gx+1 , gy))
                elif gy == MAP_HEIGHT - 1:
                    self.obstacles.add((gx , gy+1))

                if Grid_map[gx][gy] == 1:
                    self.obstacles.add((gx , gy))
        # 预先设定障碍物影响半径或其他规则，例如这里是CELL_SIZE单位的距离内
        OBSTACLE_INFLUENCE_RADIUS = 10
        self.current_path_o = []
        self.current_path = []
        # 初始化影响范围字典，键为格子坐标，值为该位置受到的最高障碍物排斥成本
        self.mode = 'obstacles'  # 初始化绘图模式为障碍物
        self.draw_obstacles()
        

    def on_click(self, event):
        cell_x = event.x // CELL_SIZE
        cell_y = event.y // CELL_SIZE
        
        if self.mode == 'obstacles':
            self.obstacles.add((cell_x, cell_y))
            self.draw_obstacles()
        elif self.mode == 'start_goal' and self.start_pos is None:
            self.start_pos = (cell_x, cell_y)
            self.draw_start_goal_obstacles()
        elif self.mode == 'start_goal' and self.goal_pos is None:
            self.goal_pos = (cell_x, cell_y)
            self.draw_start_goal_obstacles()

    
    def toggle_mode(self, event):
        if event.char == 'o':  # 假设我们使用字母'o'来切换到障碍物绘制模式
            self.mode = 'obstacles'
            # 清除当前路径
            self.clear_current_path()
            self.update_map()
        elif event.char == 's' and self.obstacles:  # 使用's'来切换到起点/终点绘制模式
            self.mode = 'start_goal'
        elif event.char == 'r' and self.start_pos is not None and self.goal_pos is not None:
            self.find_and_draw_path()
            self.mode = 'Route_planned'
        # 注意此编辑器可以在起点终点不变的情况下增加障碍物

        # 可以显示当前模式，以便用户知道他们正在做什么
        self.title(f"A* Pathfinding Map Editor - Mode: {self.mode.capitalize()}")
    
    def clear_current_path(self):
        for i in range(len(self.current_path) - 1):
            start_point_o = (self.current_path[i][0] * CELL_SIZE+0.5*CELL_SIZE, self.current_path[i][1] * CELL_SIZE+0.5*CELL_SIZE)
            end_point_o = (self.current_path[i + 1][0] * CELL_SIZE+0.5*CELL_SIZE, self.current_path[i + 1][1] * CELL_SIZE+0.5*CELL_SIZE)
            self.draw_map.line([start_point_o, end_point_o], fill=BACKGROUND_COLOR, width=3)#蓝色
        # 更新地图图像
        self.update_map()

    def draw_start_goal_obstacles(self):
        # 计算圆的外切正方形左上角和右下角的坐标
        x, y = self.start_pos[0] * CELL_SIZE, self.start_pos[1] * CELL_SIZE
        diameter = 6
        bbox = (x - 4, y - 4, x + diameter, y + diameter)
        # 绘制障碍物的圆形（外切正方形），并用边界模拟边缘颜色效果
        self.draw_map.ellipse(bbox, fill='#FFFFFF', outline='#000000', width=2)
        if self.goal_pos:
            x, y = self.goal_pos[0] * CELL_SIZE, self.goal_pos[1] * CELL_SIZE
            diameter = 8
            bbox = (x - 4, y - 4, x + diameter, y + diameter)
            # 绘制障碍物的圆形（外切正方形），并用边界模拟边缘颜色效果
            self.draw_map.ellipse(bbox, fill=GOAL_COLOR)
        self.update_map()

    def draw_obstacles(self):
        # 假设CELL_SIZE, OBSTACLE_RADIUS等变量已定义
        OBSTACLE_BORDER_WIDTH = 2  # 障碍物边界的宽度，用于模拟matplotlib中markeredgecolor的效果
        OBSTACLE_RADIUS = 5
        for obstacle in self.obstacles:
            if obstacle != self.goal_pos and obstacle != self.start_pos:
                self.draw_map.rectangle([(obstacle[0] * CELL_SIZE, obstacle[1] * CELL_SIZE),
                ((obstacle[0] + 1) * CELL_SIZE, (obstacle[1] + 1) * CELL_SIZE)],
                fill=OBSTACLE_COLOR)                
        self.update_map()

    def update_map(self):
        self.tk_image = ImageTk.PhotoImage(self.map_buffer)
        self.canvas.delete('all')
        self.canvas.create_image(0, 0, anchor='nw', image=self.tk_image)

    def bind_key_events(self):
        self.bind_all('<Key>', self.toggle_mode)  # 绑定所有键盘按键事件

    def run(self):
        self.bind_key_events()  # 在主循环开始前绑定键盘事件
        self.mainloop()

    def find_and_draw_path(self):
        path_o = a_star_algorithm_original(self.start_pos, self.goal_pos, self.obstacles)
        print(path_o)
        # 存储新路径并绘制
        self.current_path_o = path_o
        for i in range(len(path_o) - 1):
            start_point = (path_o[i][0] * CELL_SIZE, path_o[i][1] * CELL_SIZE)
            end_point = (path_o[i + 1][0] * CELL_SIZE, path_o[i + 1][1] * CELL_SIZE)
            self.draw_map.line([start_point, end_point], fill='#0000FF', width=2)
        self.update_map()
        for obstacles in self.obstacles:
            if obstacles[0]>=0 and obstacles[1]>=0 and obstacles[0]<MAP_WIDTH and obstacles[1]<MAP_HEIGHT:
                Grid_map[obstacles[0]][obstacles[1]] = 1

if __name__ == "__main__":
    app = MapEditor()
    app.run()