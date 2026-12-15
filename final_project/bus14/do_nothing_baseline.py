# do_nothing_baseline.py
# 用途：讓「什麼都不做」的 agent 在 l2rpn_case14_sandbox 上跑幾個固定情境，
#       記錄每個情境撐了幾步，當作之後 RL 演算法要超越的基準線。
import csv
import warnings
warnings.filterwarnings("ignore")  # 隱藏不影響結果的警告訊息

import grid2op
from grid2op.Agent import DoNothingAgent
from grid2op.Runner import Runner
from lightsim2grid import LightSimBackend

N_EPISODES = 10  # 要測幾個情境

# 1. 建立電網環境（第一次執行會自動下載資料）
env = grid2op.make("l2rpn_case14_sandbox", backend=LightSimBackend())

# 2. 用 Runner 讓 DoNothingAgent 依序跑第 0 ~ N_EPISODES-1 個情境
runner = Runner(**env.get_params_for_runner(), agentClass=DoNothingAgent)
results = runner.run(nb_episode=N_EPISODES,
                     episode_id=list(range(N_EPISODES)),  # 固定跑哪幾個情境
                     env_seeds=[0] * N_EPISODES,          # 固定亂數，結果可重現
                     pbar=True)                           # 顯示進度條

# 3. 印出結果並存成 CSV
rows = []
for _, scenario, total_reward, steps, max_steps in results:
    print(f"scenario {scenario}: survived {steps} / {max_steps} steps")
    rows.append([scenario, steps, max_steps, round(float(total_reward), 1)])

with open("do_nothing_baseline.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["scenario", "steps_survived", "max_steps", "total_reward"])
    writer.writerows(rows)

avg = sum(r[1] for r in rows) / len(rows)
print(f"average survived steps: {avg:.1f}")
print("saved to do_nothing_baseline.csv")