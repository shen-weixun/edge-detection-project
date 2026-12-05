這個資料夾刻意不包含人臉影像資料集。

E1、E3、E4、E5 與 DQN／DDQN 的 SimPy 實驗不需要人臉影像；它們使用虛擬 workload 與 configs/face_benchmark.json 的校準參數。

若要重新執行 E2 的真實影像校準，請依各資料集授權自行取得資料，再依 configs/e2_datasets.json 的 catalog 放置：

- LFW
- OODFace LFW-C
- CPLFW（若要重跑 cross-pose）

不要把下載的資料集、手機相片或已註冊人臉 embedding 提交到公開 repository。
