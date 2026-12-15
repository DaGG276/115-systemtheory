# 208 個動作的出處

- `bus36_asprin208.npy`：208 個拓撲動作（208 × 494，grid2op 動作向量）。
- `bus36_asprin208_rl.npy`：同樣的 208 個動作，前面多加一個「不動作」，共 209 個，給 RL2Grid 的 `--action-file` 用。

來源是 L2RPN NeurIPS 2020 的隊伍 AsprinChina 公開的動作清單：
[Aspirin96/L2RPN_NIPS_2020_a_PPO_Solution](https://github.com/Aspirin96/L2RPN_NIPS_2020_a_PPO_Solution) 的 `actions62.npy` 和 `actions146.npy`，授權是 Mozilla Public License 2.0（MPL-2.0）。

轉換程式是 `../scripts/make_asprin_actions.py`。轉換方法照他們程式裡的 `array2action`，只取向量的第 236–412 格（`change_bus` 的部分）。
