# 全局测光曝光与氛围白平衡优化规范（v1.0）

> **状态**：`APPROVED`（基于 `main` `v1.1.0`，分支 `feat/global-metering-atmosphere-wb`）  
> **审美目标**：追求符合人眼真实观感的自然影像（参考哈苏 HNCS 与经典胶片美学）——**严格不做局部区域提亮/分区改色**，完整尊重场景原始明暗反差与环境色温氛围，剔除过度饱和与“数码讨好感”，仅通过克制的全局光学调整获得自然通透的成片质感。

---

## 1. 核心设计红线

1. **严格全局单标量曝光（Uniform Global Gain）**：主体检测（人脸 / 点按对焦 / 中心区）仅用于计算整帧统一的单一曝光增益 $\Delta \text{EV}_{\text{global}}$，严禁使用空间掩膜对主体做局部单独提亮。新模式下默认关闭 Stage-3 现有 `log2` 局部暗部提亮（`local_shadow_lift = 0.0`），确保画面原始明暗光比零割裂。
2. **严格全局线性白平衡（Global Linear WB）**：白平衡仅在相机线性 RGB 域施加全局三通道增益，不做局部色温分区修改；**100% 保留原厂 AWB 的绿品偏移（Tint / $D_{uv}$）校正**，仅在色温轴（Mired）上做不完全色适应阻尼。
3. **克制色彩与自然反差**：在开启氛围白平衡与全局 ROI 测光后，同步将 Stage-3 额外饱和度/鲜艳度提升系数从旧基线的 `1.0×`（`+14%~28%`）收敛至克制区间（默认 `0.25×`，约 `+3.5%~7%`），主要依托物理软肩与胶片感曲线自然呈色，杜绝暖光场景过饱和发橙。
4. **尊重摄影师手动意图**：当用户在 App Pro 模式锁定手动 ISO/快门或手动拨动 EV 补偿时，自动退让并跳过 Stage-3 全局 ROI 自动曝光。
5. **可对比、可回退**：所有新策略通过参数与 App 开关支持与旧基线（原厂 AWB + 旧全局固定提亮 + 局部暗部提亮）做同场景 A/B 对照。

---

## 2. [P0] 全局主体锚定测光与高光/夜景护栏

### 2.1 主体 ROI 优先级与坐标映射

Camera2 预览及连拍元数据采集按以下优先级确定唯一主体 ROI（归一化至经过 `SCALER_CROP_REGION` / `digital_zoom` 裁剪后的实际输出画面 `[0, 1] × [0, 1]`）：

| 优先级 | 来源 | 区域定义 |
| :--- | :--- | :--- |
| 1 | **人脸检测**（`STATISTICS_FACE_DETECT_MODE_SIMPLE`） | 过滤低置信度与越界框后，取有效主/最大人脸框（多人脸时取面积加权并集包围框），标记 `roi_type = FACE` |
| 2 | **用户点按测光/对焦**（6 秒有效期内） | 点按归一化坐标 `(u, v)` 周围 `22% × 22%` 窗口，标记 `roi_type = TAP` |
| 3 | **默认兜底** | 画面中心 `35%` 区域配合二维高斯权重（$\sigma \approx 0.175$），标记 `roi_type = CENTER` |

### 2.2 捕获端 Auto-ETTR 交互与解耦

- 现有捕获端 Auto-ETTR（[Camera2Controller.java](../app/openisp/src/com/sm8650/openisp/camera/Camera2Controller.java)）基于 `ISO` 与 `EV100` 实施全帧一致欠曝以保护高光（`-1.50 EV ~ 0 EV`），并通过 `burstPostRawBoost = halBoost * actualEttr` 传递给 Stage-3。
- **关键修正**：
  1. `BV` 必须使用 **Auto-ETTR 欠曝前的原始测光曝光量**计算（$\text{BV} = \log_2(N^2 / t_{\text{metered}}) - \log_2(\text{ISO}_{\text{metered}} / 100)$），防止 ETTR 欠曝导致 `BV` 虚高而误判场景。
  2. 将 Stage-3 中的 ETTR 拉回倍率与全局 ROI 曝光增益解耦，取消旧的硬编码 `1.18×` 固定提亮，并将总线性倍率上限从 `4.0×` 放宽至 `8.0×`，确保 `-1.5 EV` ETTR 与 `+1.0 EV` 全局 ROI 提亮叠加时不被截断。
  3. 当画面存在小于 `1%` 面积的极亮室内射灯/灯芯时，ROI 亮度统计采用**去极值中位数（`P50`，自然忽略极端点光源）**，高光护栏采用 **`P99.0`（允许约 `1%` 纯灯芯自然削顶）**，彻底消除点光源绑架整帧曝光。

### 2.3 Stage-3 全局曝光补偿公式与护栏

在完成 Auto-ETTR 基础拉回后的线性 Display P3 亮度域（已扣黑位 `black_floor` 与 toe 预处理），统计 ROI 内的加权中位亮度 $L_{\text{roi}}$：

1. **基础目标亮度**：
   - `FACE`：$L_{\text{target,0}} = 0.21$（线性反射率，对应 sRGB 约 49% 舒适肤色亮度）
   - `TAP` / `CENTER`：$L_{\text{target,0}} = 0.18$（经典 18% 线性中灰）
2. **夜景 / 暗调 `BV` 衰减护栏（防“夜视仪化”）**：
   - 当环境亮度正常（$\text{BV} \ge 3.5$）时保持 $L_{\text{target}} = L_{\text{target,0}}$ 与 $\Delta \text{EV}_{\max} = +1.0\text{ EV}$；
   - 当进入暗光/夜景（$\text{BV} < 3.5$）时，随 `BV` 平滑衰减至 $\text{BV} \le 0.0$ 处的 $L_{\text{target}} = 0.60\, L_{\text{target,0}}$ 与 $\Delta \text{EV}_{\max} = +0.35\text{ EV}$，保留夜晚应有的暗部氛围与深邃黑位。
3. **高光抗点光源护栏（`P99.0`）**：
   - 统计全图 `P99.0` 亮度 $L_{99}$（自动忽略面积 $< 1\%$ 的射灯/灯芯）；若提亮后会使 $L_{99}$ 过度超出软肩与 `2.3 EV` HDR 承接区间（如雪景/大面积亮天空），对正向 $\Delta \text{EV}_{\text{global}}$ 做平滑阻尼，确保 SDR 底图高光层次不平。
4. **全局统一增益**：
   $$\Delta \text{EV}_{\text{global}} = \text{clamp}\!\left(\log_2\!\left(\frac{L_{\text{target}}}{L_{\text{roi}}}\right),\ \Delta \text{EV}_{\min},\ \Delta \text{EV}_{\max}^{\text{eff}}\right), \qquad G_{\text{global}} = 2^{\Delta \text{EV}_{\text{global}}}$$
   其中 $\Delta \text{EV}_{\min} = -0.3\text{ EV}$，默认 $\Delta \text{EV}_{\max} = +1.0\text{ EV}$（可配置至 `+1.2 EV`）。

---

## 3. [P1] 全局氛围保留白平衡（CIE 1960 Mired 不完全色适应）

### 3.1 色温（CCT）与绿品偏移（Tint / $D_{uv}$）精确解耦

1. 利用传感器 `ColorMatrix1`（D65, 6504K）与 `ColorMatrix2`（StdA, 2856K）迭代求解原厂 `as_shot_neutral` 对应的环境光三刺激值 $\text{XYZ}_{\text{awb}}$。
2. 将 $\text{XYZ}_{\text{awb}}$ 转换至 **CIE 1960 UCS `(u, v)`** 空间，通过高精度普朗克轨迹（Planckian locus）正交投影精确解耦：
   - 估计色温 $T_{\text{awb}}$（K）
   - 绿品偏移 $D_{uv,\text{awb}}$（相对普朗克轨迹的垂直距离，正为偏绿、负为偏品）
3. **100% 保持原厂 Tint 校正**：仅沿普朗克轨迹移动色温至 $T_{\text{final}}$，保持 $D_{uv,\text{final}} = D_{uv,\text{awb}}$，再反算 $\text{XYZ}_{\text{final}}$ 并经 `CM(T_awb)` 映射回最终的 `as_shot_neutral_final` 与线性 WB 增益。
4. **色彩矩阵一致性**：
   - `DYNAMIC_CCT` 路径：`COLOR_CORRECTION_TRANSFORM` 已标定为当前真实光源下 `WB_Cam -> Linear sRGB` 且行和归一化，直接左乘新的全局 WB 增益即可无缝保留氛围偏色且无色彩断层；
   - `DNG_CM1_CM2_BRADFORD` 路径：`CM` 按真实光源 $T_{\text{awb}}$ 插值，Bradford 色适应源白点使用 $\text{XYZ}_{\text{final}}$，确保暖/冷氛围不被 Bradford 抵消回中性灰。

## 3.2 Mired 空间不完全色适应与 `BV` 场景分流（`tanh` 软饱和 + 去黄绿琥珀补偿）

转换至感知均匀的倒数微开尔文空间 $M = 10^6 / T$，设日光锚点 $T_{\text{anchor}} = 5200\text{K}$（$M_{\text{anchor}} \approx 192.31$）。参照人眼在极暖光下色适应更充分的生理规律，采用 $C^\infty$ 平滑软饱和曲线：
$$\Delta M = \Delta M_{\text{sat}} \cdot \tanh\!\left(\frac{\beta_0\,(M_{\text{anchor}} - M_{\text{awb}})}{\Delta M_{\text{sat}}}\right), \qquad M_{\text{final}} = M_{\text{awb}} + \Delta M, \qquad T_{\text{final}} = \frac{10^6}{M_{\text{final}}}$$

使用 `smoothstep` 平滑过渡区间替代硬跳变：
- **室内暖灯/餐厅（中低 `BV`）**：$\beta_0 = 0.16$，$\Delta M_{\text{sat}} = 22\text{ mired}$（`3000K -> ~3160K`，`2700K -> ~2846K`，极暖光下自动软饱和不发黄发腻）；
- **户外夕阳/黄金时刻（高 `BV`，过渡区间 `[5.5, 8.5]`）**：$\beta_0 = 0.36$，$\Delta M_{\text{sat}} = 55\text{ mired}$；
- **冷光环境（阴天/阴影，$T_{\text{awb}} > 5600\text{K}$）**：$\beta_0 = 0.10$，$\Delta M_{\text{sat}} = 16\text{ mired}$；
- **人脸保护修正**：检测到人脸 ROI 时，$\beta_0 \times 0.72$、$\Delta M_{\text{sat}} \times 0.75$（室内）/ `0.80`（户外），兼顾氛围与自然肤色；
- **暖光去黄绿琥珀补偿**：当保留暖光（$\Delta M < 0$）时，同步在白点施加极轻微的正 $D_{uv}$ 补偿 $\delta_{D_{uv}} = \min(0.0022,\ 0.000075 \cdot |\Delta M|)$，消除普朗克轨迹切线在 `D65` 屏幕上的轻微黄绿感，使暖色呈干净的火焰/暖琥珀色调（中性白光与 `WB:还原` 下补偿严格为 `0`）。

### 3.3 App 二态白平衡快捷开关

在 `com.sm8650.openisp` 顶部工具栏提供二态切换按钮（持久化到 `SharedPreferences` 并支持 Intent 覆盖）：
- **`WB:自然`**（默认，`wb_mode = 0`）：启用上述 `tanh` 软饱和人眼色适应 + 暖琥珀去黄绿补偿；
- **`WB:还原`**（`wb_mode = 1`）：100% 原厂 AWB（用于忠实中性参考与 A/B 对照）。

---

## 4. 验收与回归门禁

1. **单测全绿**：保持现有 20 项单测全绿，新增单测覆盖：
   - `< 1%` 面积极亮点光源下的曝光抗干扰性（`L_roi` 与 `P99.0` 稳定性）；
   - 全局 ROI 曝光增益单调性、上下限钳位、夜景 `BV` 衰减、以及手动模式退让；
   - CIE 1960 `(u, v)` + `Duv` 解耦与 `T_awb ↔ RGB gains` 往返精度、Mired `BV` 分流边界、人脸折减系数、`日光 5200K` 模式及 `CM1/CM2 + Bradford` 暖色保持；
   - 12MP 增量耗时 `< 5 ms`。
2. **Android 端侧构建**：`libmyrawpipe.so` + `sm8650-openisp.apk` 零警告/零错误编译通过。
3. **离线 DNG A/B 评估报告**：在 `local_data/raw_datasets/` 现有多场景 16-bit 线性 DNG（室内暖灯、暗光夜景、2.1× ISZ、超广/日常等）上运行旧基线 vs 新策略离线对比，记录 `BV`、$L_{\text{roi}}$、$\Delta \text{EV}_{\text{global}}$、$T_{\text{awb}} \rightarrow T_{\text{final}}$ 与画质统计结论，写入 `reports/global_metering_atmosphere_wb.md`。
