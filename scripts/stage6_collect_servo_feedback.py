
from pathlib import Path
import csv
import time
from datetime import datetime

from lerobot.motors import (
    Motor,
    MotorNormMode,
    SerialMotorsBus,
)


# ==================================================
# 1. 用户配置
# ==================================================

# Windows 设备管理器中查看
PORT = "COM5"

# 当前实验姿态名称
POSE_LABEL = "pose_A"

# 采集时间
DURATION = 8.0

# 采样频率
SAMPLE_HZ = 5.0

# 只采集五个机械臂关节
ARM_MOTORS = {

    "shoulder_pan": 1,

    "shoulder_lift": 2,

    "elbow_flex": 3,

    "wrist_flex": 4,

    "wrist_roll": 5,

}

# 输出目录
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "stage6"
    / "feedback"
)


# ==================================================
# 2. 创建电机总线
# ==================================================

def create_motor_bus():

    motors = {

        name: Motor(
            motor_id,
            "sts3215",
            MotorNormMode.RANGE_M100_100
        )

        for name, motor_id in ARM_MOTORS.items()

    }

    bus = SerialMotorsBus(

        port=PORT,

        motors=motors,

    )

    return bus


# ==================================================
# 3. 批量读取寄存器
# ==================================================

def read_register(
    bus,
    register_name
):

    return bus.sync_read(

        register_name,

        list(ARM_MOTORS.keys()),

        normalize=False,

        num_retry=2,

    )


# ==================================================
# 4. 主程序
# ==================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_path = (
        OUTPUT_DIR
        / f"{POSE_LABEL}_{timestamp}.csv"
    )

    bus = create_motor_bus()

    print("Connecting to SO101 servos...")

    bus.connect()

    print("Connected successfully.")

    print("\nMotors:")

    print(list(ARM_MOTORS.keys()))

    print("\nStart collecting feedback...")

    sample_period = 1.0 / SAMPLE_HZ

    start_time = time.perf_counter()

    sample_index = 0

    try:

        with open(
            output_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(

                file,

                fieldnames=[
                    "sample_index",
                    "timestamp",
                    "elapsed_time",
                    "pose_label",

                    *[
                        f"{motor}_{field}"

                        for motor in ARM_MOTORS

                        for field in [

                            "position_raw",

                            "load_bus",

                            "current_raw",

                            "speed_bus",

                            "voltage_raw",

                            "temperature_c",

                            "status_raw",

                        ]

                    ]

                ]

            )

            writer.writeheader()

            while True:

                loop_start = time.perf_counter()

                elapsed = (
                    loop_start - start_time
                )

                if elapsed >= DURATION:

                    break

                # ==================================
                # 读取五个关节的位置和状态
                # ==================================

                position = read_register(
                    bus,
                    "Present_Position"
                )

                load = read_register(
                    bus,
                    "Present_Load"
                )

                current = read_register(
                    bus,
                    "Present_Current"
                )

                speed = read_register(
                    bus,
                    "Present_Speed"
                )

                voltage = read_register(
                    bus,
                    "Present_Voltage"
                )

                temperature = read_register(
                    bus,
                    "Present_Temperature"
                )

                status = read_register(
                    bus,
                    "Status"
                )

                # ==================================
                # 整理数据
                # ==================================

                row = {

                    "sample_index": sample_index,

                    "timestamp": datetime.now().isoformat(),

                    "elapsed_time": elapsed,

                    "pose_label": POSE_LABEL,

                }

                for motor in ARM_MOTORS:

                    row[
                        f"{motor}_position_raw"
                    ] = position[motor]

                    row[
                        f"{motor}_load_bus"
                    ] = load[motor]

                    row[
                        f"{motor}_current_raw"
                    ] = current[motor]

                    row[
                        f"{motor}_speed_bus"
                    ] = speed[motor]

                    row[
                        f"{motor}_voltage_raw"
                    ] = voltage[motor]

                    row[
                        f"{motor}_temperature_c"
                    ] = temperature[motor]

                    row[
                        f"{motor}_status_raw"
                    ] = status[motor]

                writer.writerow(row)

                file.flush()

                # ==================================
                # 控制台输出
                # ==================================

                print(
                    f"Sample {sample_index:04d} | "
                    f"Time {elapsed:.2f}s | "
                    f"Shoulder Current: "
                    f"{current['shoulder_lift']}"
                )

                sample_index += 1

                # ==================================
                # 控制采样周期
                # ==================================

                execution_time = (
                    time.perf_counter()
                    - loop_start
                )

                remaining = (
                    sample_period - execution_time
                )

                if remaining > 0:

                    time.sleep(remaining)

    finally:

        # 不主动关闭舵机扭矩。
        # 避免机械臂在当前姿态下突然失去保持力。

        if bus.is_connected:

            bus.disconnect(
                disable_torque=False
            )

    print("\n========== Collection Finished ==========")

    print("Samples:", sample_index)

    print("Saved to:")

    print(output_path)

    print("==========================================")


if __name__ == "__main__":

    main()
