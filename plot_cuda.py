import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv("Stats_cuda.txt", sep=";")

plt.figure(figsize=(9, 6))
for block in sorted(df["block_x"].unique()):
    sub = df[df["block_x"] == block]
    plt.plot(sub["N"], sub["time_ms"], marker="o", label=f"{block}x{block}")

plt.title("Зависимость времени выполнения от размера матрицы")
plt.xlabel("Размер матрицы N")
plt.ylabel("Время выполнения, мс")
plt.grid(True, alpha=0.3)
plt.legend(title="Размер блока")
plt.tight_layout()
plt.savefig("time_vs_size_cuda.png", dpi=200)
plt.show()

