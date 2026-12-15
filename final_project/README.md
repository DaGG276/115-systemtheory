# 系統理論期末專題：用強化學習做電網調度（Grid2Op）

**期末報告：[`final_report.md`](final_report.md)**（三個電網的結果和跨電網的發現）

Kuan 負責的部分，共三塊：

1. **bus14 復刻**：在 14 節點電網（`l2rpn_case14_sandbox`）上，照 RL2Grid 論文（arXiv 2503.23101）的設定，訓練 PPO、DQN、SAC 三種演算法。每種演算法有三種版本：原版（V）、加 idle 規則（I）、加 recovery 規則（R），共 9 個設定。
2. **bus36 DQN（組上分工的方向 A）**：在 36 節點電網（`bus36-MO-v0` = `l2rpn_neurips_2020_track1_small`）上，用全組的共同設定，比較四種 DQN 變體：vanilla、Double、Dueling、Double + Dueling + PER，各跑 3 個種子。
3. **bus118 DQN 試跑**：在 118 節點電網（`bus118-MOB-v0` = `l2rpn_wcci_2022`）上，用和 bus36 一樣的設定訓練 1 個 Double DQN。動作清單是 RL2Grid 內建的前 50 個。

平台：Grid2Op 1.12.4。訓練程式用 [RL2Grid](https://github.com/emarche/RL2Grid)（commit `6cd81a1`），加上我們自己的修改（見 `patches/`）。

## 資料夾內容

```
final_project/
├── final_report.md            期末報告
├── patches/
│   ├── rl2grid_kuan.patch     RL2Grid 的修改（對 commit 6cd81a1），每一處都標了 [Kuan project]
│   └── team_evaluate.patch    組員評估程式 final/scripts/evaluate.py 的修改（讓它讀得了 DQN 存檔）
├── figures/                   Fig. 1–10（PNG 300 dpi + PDF），英文圖說在 captions.md
├── bus14/
│   ├── run_rl2grid.sh         啟動一個訓練（論文 Table F.1 的參數）
│   ├── queue_runner.sh        排隊程式（同時最多 2 個訓練）
│   ├── evaluate.py            在測試情境 0000–0009 上考試
│   ├── make_test_curve.py     考 19 個等距快照 + 最終模型
│   ├── plot_results.py        畫 Fig. 1–5
│   ├── do_nothing_baseline.py / .csv
│   └── results/               每個設定的考試結果（summary_formal_runs.csv 是總表，curve/ 是測試學習曲線）
│       └── team_eval/         用組員的評估程式補考：Greedy-50、DQN/PPO 加依序模擬（run_bus14_team_eval.sh）
├── bus36/
│   ├── report_dqn36.md        bus36 DQN 的完整報告（寫給全組）
│   ├── run_dqn36.sh           啟動一個訓練
│   ├── queue_runner.sh        排隊程式（同時最多 4 個訓練）
│   ├── scripts/               考試、成對比較、畫 Fig. 6–8、208 動作檔轉換
│   ├── data/                  AsprinChina 208 個動作（說明見 data/NOTICE.md）
│   └── results/               考試結果（summary_dqn36_seed_mean.csv 是 3 個種子的平均）
└── bus118/
    ├── run_dqn118.sh          啟動一個訓練
    ├── scripts/               考試（after_dqn118.py）、成對比較（paired_dqn118.py）、畫 Fig. 9–10（plot_final_report.py）
    ├── splits/                bus118 的 train/val/test 切分（用組員的 make_split.py 規則產生）
    └── results/               考試結果（summary_dqn118.csv 是總表，train_eval_*.csv 是訓練中評估）
```

**沒有放上來的東西**：模型檔和中途快照（約 6 GB）、訓練紀錄（log）、電網情境資料，以及組員 Frank 的檔案（報告、手冊、切分檔、他寫的程式和結果）。Frank 的檔案在 [jcjhang/system-theory](https://github.com/jcjhang/system-theory) 的 `final/`。

## 主要結果

### bus14：測試情境 0000–0009，最終模型的存活率

存活率 = 平均撐過的步數 ÷ 8064（一個情境的總步數）。do-nothing（什麼都不做）是 14.9%。每個設定只有 1 個種子。

| 演算法 | 原版 V | 加 idle 規則 I | 加 recovery 規則 R |
|---|---|---|---|
| PPO | 96.7% | 88.3% | 96.7% |
| DQN | 5.2% | 96.4% | 69.5% |
| SAC | 9.9% | 19.5% | 12.5% |

論文表 2 的值是訓練中評估的結果，沒有獨立的測試集，所以不能直接和上表比較。兩種數字都列在 `bus14/results/summary_formal_runs.csv`。

### bus36：58 個測試情境，最終模型的存活率（3 個種子的平均）

| 變體 | 只靠模型 | 依序模擬、夠安全就停 |
|---|---|---|
| vanilla | 20.7% | 37.6% |
| Double | 20.2% | 36.9% |
| Dueling | 21.1% | 35.9% |
| Double + Dueling + PER | 20.0% | 38.7% |

對照組（同一批情境）：do-nothing 5.9%、reconnect 10.0%、Greedy-208 20.2%。四個變體之間的差距都在 95% 信賴區間內，看不出哪個比較好。詳細分析見 `bus36/report_dqn36.md`。

### bus118：167 個測試情境，最終模型的存活率（1 個種子）

| 方法 | 存活率 |
|---|---|
| Do-nothing | 23.3% |
| Reconnect | 25.6% |
| Greedy-50 | 34.2% |
| DQN，只靠模型 | 31.2% |
| DQN，依序模擬 | 34.3% |

RL2Grid 的前 50 個動作有 47 個在同一個變電站，加上模擬後也只和 Greedy 打平。分析見 `final_report.md` 第 5、6 節。

## 怎麼重現

### 1. 環境

```
conda create -n rl2grid python=3.12
conda activate rl2grid
pip install grid2op==1.12.4 lightsim2grid==1.3.0 "numpy<2" gymnasium==0.29.1 torch stable-baselines3==2.3.2 tensorboard wandb
```

- numpy 必須小於 2：RL2Grid 的 recovery 規則用到 `np.in1d`，numpy 2 已經刪掉了。
- gymnasium 必須是 0.29：RL2Grid 用到 `infos["final_observation"]`，新版已經拿掉了。
- 不要執行 RL2Grid 的 `pip install .`：它的 setup.py 會把 grid2op 換成 1.11.0。

### 2. 資料夾配置

腳本裡的路徑都是相對路徑，要照下面的方式擺放：

```
工作資料夾/
├── RL2Grid/        git clone https://github.com/emarche/RL2Grid，checkout 6cd81a1，
│                   套用 patches/rl2grid_kuan.patch，解壓 env/action_spaces.zip
├── （bus14/ 裡的所有檔案）
└── team/           （bus36/ 和 bus118/ 裡的所有檔案，合併在一起）
    ├── RL2Grid -> ../RL2Grid           捷徑
    ├── splits/bus36-MO-v0.json         從 Frank 的 repo final/splits/ 下載（bus118 的切分已附在 bus118/splits/）
    └── scripts/evaluate.py, baselines.py
                                        從 Frank 的 repo final/scripts/ 下載，
                                        evaluate.py 再套用 patches/team_evaluate.patch
```

套用 RL2Grid 的修改：

```
cd RL2Grid
git checkout 6cd81a1
git apply ../patches/rl2grid_kuan.patch
```

### 3. 訓練和考試

```
./run_rl2grid.sh PPO I 0 10              # bus14：PPO + idle 規則，種子 0，10 個平行副本
./team/run_dqn36.sh dueling 0            # bus36：Dueling DQN，種子 0
./team/run_dqn118.sh double 0            # bus118：Double DQN，種子 0
python evaluate.py <模型檔路徑>           # bus14：考測試情境 0000–0009
```

每個訓練最多跑 46.5 小時（論文的限制），每 5 萬步存一次快照。bus36 的考試和畫圖步驟見 `bus36/report_dqn36.md` 的附錄。

## 出處

- RL2Grid：Enrico Marchesini 等，MIT License。`patches/rl2grid_kuan.patch` 是對它的修改。其中切分檔、動作檔、出手門檻、macro reward 和抽樣 bug 修正，是把組員 Frank 的修改合併進 grid2op 1.12.4 版。
- bus36、bus118 的共同設定（切分規則、208 個動作、門檻 0.85、macro reward）來自組員 Frank 的手冊（[jcjhang/system-theory](https://github.com/jcjhang/system-theory) `final/baseline.md`）。
- 208 個動作：AsprinChina，MPL-2.0，見 `bus36/data/NOTICE.md`。
