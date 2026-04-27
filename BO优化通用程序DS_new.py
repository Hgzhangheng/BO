import numpy as np
import os
import math
import sys
import re
import matplotlib.pyplot as plt
from skopt import Optimizer
from skopt.space import Real
from skopt.learning import GaussianProcessRegressor
from skopt.learning.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

# ===============================
# 显示程序标题
# ===============================
def show_title():
    """居中显示程序标题和版权信息"""
    width = 80  # 假设控制台宽度为80字符
    title = "基于贝叶斯优化的实验设计程序1.0"
    copyright = "开发者版权所有2026"
    print("\n" + title.center(width))
    print(copyright.center(width) + "\n")

# ===============================
# 文件管理函数
# ===============================
def get_existing_data_files():
    """返回当前目录下所有符合 BO_data_XX.txt 格式的文件名列表（按编号排序）"""
    pattern = re.compile(r'^BO_data_(\d{2})\.txt$')
    files = []
    for f in os.listdir('.'):
        m = pattern.match(f)
        if m:
            files.append((int(m.group(1)), f))
    files.sort()  # 按编号排序
    return [f for _, f in files]

def get_next_filename():
    """生成下一个可用编号的文件名，如 BO_data_01.txt, BO_data_02.txt ..."""
    existing = get_existing_data_files()
    max_num = 0
    for f in existing:
        m = re.search(r'(\d{2})', f)
        if m:
            num = int(m.group(1))
            if num > max_num:
                max_num = num
    next_num = max_num + 1
    return f"BO_data_{next_num:02d}.txt"

# ===============================
# 工具函数
# ===============================
def is_valid(y):
    """判断目标值是否合法（必须为正数）"""
    return not (math.isinf(y) or math.isnan(y) or y <= 0)

def check_bounds(x, mins, maxs):
    """检查建议值是否在范围内（给出警告，不强制修正）"""
    for i, (xi, lo, hi) in enumerate(zip(x, mins, maxs)):
        if xi < lo or xi > hi:
            print(f"警告：变量{i+1}值{xi:.3f}超出范围[{lo}, {hi}]")
    return True

def format_suggestion(x):
    """将建议点格式化为保留三位小数的字符串列表，用于显示"""
    return [f"{v:.3f}" for v in x]

# ===============================
# 读写数据文件
# ===============================
def load_all(filename):
    """从指定文件加载元数据、实验数据和待测点"""
    meta, data, pending = {}, [], None

    if not os.path.exists(filename):
        return meta, data, pending

    section = None

    with open(filename, "r") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            if line.startswith("#"):
                section = line
                continue

            if section == "# META":
                if "=" in line:
                    try:
                        k, v = line.split("=")
                        meta[k.strip()] = float(v.strip())
                    except:
                        continue

            elif section == "# DATA":
                if "|" in line:
                    try:
                        x_part, y_part = line.split("|")
                        x = list(map(float, x_part.split(",")))
                        y = float(y_part)
                        if is_valid(y):
                            data.append((x, y))
                    except:
                        continue

            elif section == "# PENDING":
                try:
                    pending = list(map(float, line.split(",")))
                except:
                    continue

    return meta, data, pending

def save_all(filename, meta, data, pending):
    """保存元数据、实验数据和待测点到指定文件"""
    with open(filename, "w") as f:

        f.write("# META\n")
        for k, v in meta.items():
            f.write(f"{k}={v}\n")

        f.write("\n# DATA\n")
        for x, y in data:
            x_str = ",".join(f"{xi:.3f}" for xi in x)
            f.write(x_str + f" | {y}\n")

        if pending:
            f.write("\n# PENDING\n")
            pending_str = ",".join(f"{p:.3f}" for p in pending)
            f.write(pending_str + "\n")

# ===============================
# 总结输出 + 绘图
# ===============================
def summarize(data):
    if not data:
        print("\n========== 暂无有效实验数据 ==========")
        return

    print("\n========== 实验结果汇总 ==========")

    data_sorted = sorted(data, key=lambda x: x[1], reverse=True)

    print("\n排名（按目标值降序）：")
    for i, (x, y) in enumerate(data_sorted):
        x_str = [f"{xi:.3f}" for xi in x]
        print(f"{i+1:>2}. x={x_str}, y={y}")

    best_x, best_y = data_sorted[0]
    best_x_str = [f"{xi:.3f}" for xi in best_x]
    print("\n最优方案:", best_x_str)
    print("最优目标值:", best_y)

    # 收敛曲线
    best_hist = []
    current_best = -np.inf

    for _, y in data:
        if y > current_best:
            current_best = y
        best_hist.append(current_best)

    plt.figure()
    plt.plot(best_hist, marker='o')
    plt.xlabel("Iteration")
    plt.ylabel("Best Objective")
    plt.title("Bayesian Optimization")
    plt.grid()
    plt.show()

# ===============================
# 主流程
# ===============================
def main():
    show_title()  # 显示程序标题和版权

    # 1. 选择数据文件
    print(">>> 数据文件管理")
    files = get_existing_data_files()
    if files:
        print("发现已有数据文件：")
        for i, f in enumerate(files, 1):
            print(f"  {i}. {f}")
        choice = input("请选择：\n  0 - 新建文件\n  1至N - 读取已有文件\n输入数字: ").strip()
        if choice == "0":
            data_filename = get_next_filename()
            print(f">>> 将新建数据文件: {data_filename}")
            meta, data, pending = {}, [], None
            use_existing = False
        else:
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(files):
                    data_filename = files[idx]
                    print(f">>> 读取数据文件: {data_filename}")
                    meta, data, pending = load_all(data_filename)
                    if not data:
                        print(">>> 文件中无有效数据，将作为新建任务处理")
                        use_existing = False
                    else:
                        use_existing = True
                else:
                    print(">>> 无效选择，将新建文件")
                    data_filename = get_next_filename()
                    print(f">>> 新建数据文件: {data_filename}")
                    meta, data, pending = {}, [], None
                    use_existing = False
            except:
                print(">>> 输入无效，将新建文件")
                data_filename = get_next_filename()
                print(f">>> 新建数据文件: {data_filename}")
                meta, data, pending = {}, [], None
                use_existing = False
    else:
        print(">>> 未发现已有数据文件，将新建")
        data_filename = get_next_filename()
        print(f">>> 新建数据文件: {data_filename}")
        meta, data, pending = {}, [], None
        use_existing = False

    # 2. 如果使用已有数据，则提取元数据
    if use_existing:
        n_dim = int(meta.get("n_dim", len(data[0][0])))
        threshold = meta.get("threshold", 100)
        mins = [meta.get(f"min_{i}", 0.0) for i in range(n_dim)]
        maxs = [meta.get(f"max_{i}", 1.0) for i in range(n_dim)]

        print(f">>> 已读取 {len(data)} 条数据")
        print(f">>> 变量维度: {n_dim}")
        for i in range(n_dim):
            print(f"    变量{i+1} 范围: [{mins[i]}, {maxs[i]}]")
    else:
        # 3. 新建优化任务：输入参数
        print(">>> 新建优化")
        n_dim = int(input("变量个数: ").strip())
        threshold = float(input("目标值停止阈值: ").strip())

        mins = []
        maxs = []
        for i in range(n_dim):
            lo = float(input(f"变量{i+1} 最小值: ").strip())
            hi = float(input(f"变量{i+1} 最大值: ").strip())
            if lo >= hi:
                print("错误：最小值必须小于最大值，请重新输入")
                input("按任意键退出...")
                sys.exit(1)
            mins.append(lo)
            maxs.append(hi)

        while True:
            n_init = int(input("初始实验组数: ").strip())
            if n_init > 0:
                break
            print("初始实验组数必须大于0，请重新输入。")

        data = []
        for i in range(n_init):
            print(f"\n实验 {i+1}")
            while True:
                x_input = input(f"输入 {n_dim} 个变量值，用空格分隔: ").strip()
                try:
                    x = list(map(float, x_input.split()))
                    if len(x) != n_dim:
                        print(f"需要 {n_dim} 个值，请重新输入")
                        continue
                    for j, (xj, lo, hi) in enumerate(zip(x, mins, maxs)):
                        if xj < lo or xj > hi:
                            print(f"变量{j+1}值{xj:.3f}超出范围[{lo}, {hi}]，建议重新输入")
                    break
                except:
                    print("输入格式错误，请重新输入")
            while True:
                y = float(input("输入结果: ").strip())
                if is_valid(y):
                    break
                print("目标值无效（必须 > 0），请重新输入。")
            data.append((x, y))

        # 保存元数据
        meta = {
            "n_dim": n_dim,
            "threshold": threshold
        }
        for i in range(n_dim):
            meta[f"min_{i}"] = mins[i]
            meta[f"max_{i}"] = maxs[i]

        save_all(data_filename, meta, data, None)
        print(f">>> 初始数据已保存至 {data_filename}")

    # 4. 构建优化器
    space = [Real(mins[i], maxs[i]) for i in range(n_dim)]
    kernel = ConstantKernel(1.0) * Matern(nu=2.5) + WhiteKernel()
    gpr = GaussianProcessRegressor(normalize_y=True)
    optimizer = Optimizer(space, base_estimator=gpr)

    # 喂入历史数据
    for x, y in data:
        optimizer.tell(x, -y)

    # 5. 处理 pending（未完成实验）
    if pending:
        print(f"\n>>> 发现未完成实验 (Pending): {[f'{p:.3f}' for p in pending]}")
        while True:
            y_str = input("请输入该实验结果 (输入 0 结束，-1 保留 pending 并退出): ").strip()
            try:
                y = float(y_str)
            except:
                print("请输入数字")
                continue

            if y == 0:
                summarize(data)
                input("按任意键退出...")
                sys.exit(0)

            if y == -1:
                print(">>> 保留 pending 点，程序退出。下次运行将继续询问。")
                input("按任意键退出...")
                sys.exit(0)

            if not is_valid(y):
                print("目标值无效 (必须 > 0)，请重新输入")
                continue

            data.append((pending, y))
            save_all(data_filename, meta, data, None)
            optimizer.tell(pending, -y)
            break

    # 6. 优化循环
    print("\n>>> 开始优化")
    print("0 = 结束并输出结果")
    print("-1 = 保存当前建议并退出（下次继续）")

    best_y = max([y for _, y in data]) if data else -np.inf

    while True:
        x_raw = optimizer.ask()
        check_bounds(x_raw, mins, maxs)

        suggestion_display = format_suggestion(x_raw)
        print("\n建议方案:", suggestion_display)

        y_input = input("输入实验结果: ").strip()
        try:
            y = float(y_input)
        except:
            print("请输入数字")
            continue

        if y == 0:
            summarize(data)
            input("按任意键退出...")
            break

        if y == -1:
            save_all(data_filename, meta, data, x_raw)
            print(f">>> 已保存待实验点至 {data_filename}，程序退出")
            input("按任意键退出...")
            break

        if not is_valid(y):
            print("目标值无效 (必须 > 0)，请重新输入或输入 0 结束")
            continue

        data.append((x_raw, y))
        save_all(data_filename, meta, data, None)

        optimizer.tell(x_raw, -y)

        if y > best_y:
            best_y = y

        print("当前最优:", best_y)

        if best_y >= threshold:
            print(">>> 达到目标阈值")
            summarize(data)
            input("按任意键退出...")
            break

if __name__ == "__main__":
    main()
