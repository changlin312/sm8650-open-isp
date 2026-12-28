package com.sm8650.openisp.ui

import android.graphics.Color as AndroidColor
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.sm8650.openisp.settings.OpenIspSettings
import com.sm8650.openisp.ui.theme.OpenIspPalette
import com.sm8650.openisp.ui.theme.OpenIspTheme
import kotlinx.collections.immutable.ImmutableList
import kotlinx.collections.immutable.persistentListOf
import ui.feice.mochi.basic.MochiConfirmationDialog
import ui.feice.mochi.basic.MochiDialogAction
import ui.feice.mochi.basic.MochiDialogActionRole
import ui.feice.mochi.basic.MochiSegmentedControl
import ui.feice.mochi.basic.MochiSwitch
import ui.feice.mochi.icons.MochiLucideIcon
import ui.feice.mochi.list.MochiListButton
import ui.feice.mochi.list.MochiListRow
import ui.feice.mochi.list.MochiListSection
import ui.feice.mochi.list.MochiListSliderRow
import ui.feice.mochi.navigation.MochiBackButton
import ui.feice.mochi.navigation.MochiLargeTitleScaffold
import ui.feice.mochi.theme.MochiTheme
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt

class SettingsActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.light(AndroidColor.TRANSPARENT, AndroidColor.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.light(AndroidColor.TRANSPARENT, AndroidColor.TRANSPARENT),
        )
        super.onCreate(savedInstanceState)
        setContent {
            OpenIspTheme(darkTheme = false) {
                SettingsScreen(onBack = { finish() })
            }
        }
    }
}

private val JPEG_PRESETS = intArrayOf(88, 92, 95, 98, 100)
private val JPEG_PRESET_LABELS = persistentListOf("88", "92 推荐", "95", "98", "100")

private val HDR_VALUES = floatArrayOf(0.0f, 1.8f, 2.3f, 2.8f)
private val HDR_LABELS = persistentListOf("关闭", "1.8 EV", "2.3 EV", "2.8 EV")

private val WB_MODE_LABELS = persistentListOf("自然（推荐）", "还原（原厂）")

private val WB_STRENGTH_PRESETS = floatArrayOf(0.25f, 0.50f, 0.75f, 1.00f)
private val WB_STRENGTH_LABELS = persistentListOf("0.25 轻", "0.50 推荐", "0.75 浓", "1.00 强")

private val VIBRANCE_PRESETS = floatArrayOf(0.00f, 0.25f, 0.50f, 0.75f)
private val VIBRANCE_LABELS = persistentListOf("0.00 默认", "0.25 轻", "0.50 鲜明", "0.75 浓郁")

private val EXP_POLICY_LABELS = persistentListOf("全局 ROI（自然）", "旧基线（提亮）")

private val FRAME_VALUES = intArrayOf(0, 4, 6, 8)
private val FRAME_LABELS = persistentListOf("自动", "4 帧", "6 帧", "8 帧")

private val ALPHA_LABELS = persistentListOf("自适应保真", "全 AI (1.0)")

private val VIDEO_BITRATE_PRESETS = intArrayOf(20, 60, 120, 180)
private val VIDEO_BITRATE_LABELS = persistentListOf("20M", "60M", "120M", "180M 推荐")
private val VIDEO_EIS_LABELS = persistentListOf("纯光学 OIS（零裁切）", "OIS + 电子防抖")
private val GALLERY_APP_LABELS = persistentListOf("Google 相册", "系统相册")

@Composable
private fun SettingsScreen(onBack: () -> Unit) {
    val ctx = LocalContext.current

    var jpegQuality by remember { mutableIntStateOf(OpenIspSettings.getJpegQuality(ctx)) }
    var saveDng by remember { mutableStateOf(OpenIspSettings.getSaveDng(ctx)) }
    var mfsr15x by remember { mutableStateOf(OpenIspSettings.getMfsr15x(ctx)) }
    var hdrHeadroom by remember { mutableFloatStateOf(OpenIspSettings.getHdrHeadroom(ctx)) }
    var wbMode by remember { mutableIntStateOf(OpenIspSettings.getWbMode(ctx)) }
    var wbStrength by remember { mutableFloatStateOf(OpenIspSettings.getWbStrength(ctx)) }
    var vibrance by remember { mutableFloatStateOf(OpenIspSettings.getVibrance(ctx)) }
    var expPolicy by remember { mutableIntStateOf(OpenIspSettings.getExpPolicy(ctx)) }
    var liveVideoGain by remember { mutableFloatStateOf(OpenIspSettings.getLiveVideoGain(ctx)) }
    var burstFrames by remember { mutableIntStateOf(OpenIspSettings.getBurstFrames(ctx)) }
    var fullAiAlpha by remember { mutableStateOf(OpenIspSettings.getFullAiAlpha(ctx)) }
    var showEngHud by remember { mutableStateOf(OpenIspSettings.getShowEngHud(ctx)) }
    var showLevel by remember { mutableStateOf(OpenIspSettings.getShowLevel(ctx)) }
    var videoBitrateMbps by remember { mutableIntStateOf(OpenIspSettings.getVideoBitrateMbps(ctx)) }
    var videoEis by remember { mutableStateOf(OpenIspSettings.getVideoEis(ctx)) }
    var galleryApp by remember { mutableIntStateOf(OpenIspSettings.getGalleryApp(ctx)) }
    var showResetDialog by remember { mutableStateOf(false) }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(MochiTheme.colorScheme.background),
    ) {
        MochiLargeTitleScaffold(
            title = "相机与显影设置",
            navigationIcon = { MochiBackButton(onClick = onBack) },
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(bottom = 28.dp),
                verticalArrangement = Arrangement.spacedBy(18.dp),
            ) {
                // ================= Section 1: 画质与输出 =================
                MochiListSection(header = "画质与输出") {
                    val jpegTag = when (jpegQuality) {
                        92 -> "Q92 推荐"
                        100 -> "Q100 极限"
                        else -> "Q$jpegQuality"
                    }
                    MochiListSliderRow(
                        value = jpegQuality.toFloat(),
                        onValueChange = { v ->
                            val q = v.roundToInt().coerceIn(85, 100)
                            jpegQuality = q
                            OpenIspSettings.setJpegQuality(ctx, q)
                        },
                        valueRange = 85f..100f,
                        steps = 14,
                        title = "JPEG 压缩质量",
                        valueText = jpegTag,
                        supportingText = "默认 Q92 为视觉无损甜点档（体积省 ~27%）；Q98/100 体积明显增大。",
                    )

                    val jpegPresetIdx = JPEG_PRESETS.indexOfFirst { it == jpegQuality }
                    if (jpegPresetIdx >= 0) {
                        SegmentedRowContainer(
                            selectedIndex = jpegPresetIdx,
                            items = JPEG_PRESET_LABELS,
                            onSelect = { idx ->
                                val q = JPEG_PRESETS[idx]
                                jpegQuality = q
                                OpenIspSettings.setJpegQuality(ctx, q)
                            },
                        )
                    } else {
                        SegmentedRowContainer(
                            selectedIndex = nearestIntIndex(JPEG_PRESETS, jpegQuality),
                            items = JPEG_PRESET_LABELS,
                            onSelect = { idx ->
                                val q = JPEG_PRESETS[idx]
                                jpegQuality = q
                                OpenIspSettings.setJpegQuality(ctx, q)
                            },
                        )
                    }

                    MochiListRow(
                        title = "保存 16-bit 线性 DNG",
                        subtitle = "保留融合降噪后的 16-bit 底片（约 24 MB）。",
                        leading = { SettingsIcon("aperture") },
                        trailing = {
                            MochiSwitch(
                                checked = saveDng,
                                onCheckedChange = {
                                    saveDng = it
                                    OpenIspSettings.setSaveDng(ctx, it)
                                },
                            )
                        },
                    )

                    MochiListRow(
                        title = "主摄 1.5× 超分（27MP）",
                        subtitle = "1.0×–1.99× 启用 6000×4500 重建，其余自动回退 12M。",
                        leading = { SettingsIcon("sparkles") },
                        trailing = {
                            MochiSwitch(
                                checked = mfsr15x,
                                onCheckedChange = {
                                    mfsr15x = it
                                    OpenIspSettings.setMfsr15x(ctx, it)
                                },
                            )
                        },
                    )

                    LabeledSegmentBlock(
                        icon = "sun",
                        title = "Ultra HDR 高光余量",
                        subtitle = "ISO 21496-1 Gain Map，仅扩展高光动态范围；关闭则输出纯 Display P3 SDR。",
                        items = HDR_LABELS,
                        selectedIndex = nearestFloatIndex(HDR_VALUES, hdrHeadroom),
                        onSelect = { idx ->
                            val v = HDR_VALUES[idx]
                            hdrHeadroom = v
                            OpenIspSettings.setHdrHeadroom(ctx, v)
                        },
                    )
                }

                // ================= Section 2: 曝光与色彩 =================
                MochiListSection(header = "曝光与色彩") {
                    LabeledSegmentBlock(
                        icon = "palette",
                        title = "白平衡策略",
                        subtitle = "自然：模拟人眼不完全色适应（tanh 软饱和 + 去黄绿暖琥珀轴）；还原：100% 原厂 AWB。",
                        items = WB_MODE_LABELS,
                        selectedIndex = if (wbMode == 1) 1 else 0,
                        onSelect = { idx ->
                            wbMode = idx
                            OpenIspSettings.setWbMode(ctx, idx)
                        },
                    )

                    val naturalWbEnabled = (wbMode == 0)
                    val wbStrTag = when {
                        abs(wbStrength - 0.50f) < 0.01f -> "0.50 推荐"
                        wbStrength < 0.01f -> "0.00 同还原"
                        else -> String.format(Locale.US, "%.2f", wbStrength)
                    }
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .alpha(if (naturalWbEnabled) 1f else 0.42f),
                    ) {
                        MochiListSliderRow(
                            value = wbStrength,
                            onValueChange = { v ->
                                val snapped = ((v / 0.05f).roundToInt().coerceIn(0, 20)) * 0.05f
                                wbStrength = snapped
                                OpenIspSettings.setWbStrength(ctx, snapped)
                            },
                            valueRange = 0f..1f,
                            steps = 19,
                            enabled = naturalWbEnabled,
                            title = "自然白平衡氛围系数",
                            valueText = wbStrTag,
                            supportingText = "步进 0.05：0.00 等同原厂还原，0.50 为推荐默认，越大保留越多环境光氛围。",
                        )
                        SegmentedRowContainer(
                            selectedIndex = nearestFloatIndex(WB_STRENGTH_PRESETS, wbStrength),
                            items = WB_STRENGTH_LABELS,
                            enabled = naturalWbEnabled,
                            onSelect = { idx ->
                                val v = WB_STRENGTH_PRESETS[idx]
                                wbStrength = v
                                OpenIspSettings.setWbStrength(ctx, v)
                            },
                        )
                    }

                    val vibTag = if (vibrance < 0.01f) {
                        "0.00 默认"
                    } else {
                        String.format(Locale.US, "+%.2f", vibrance)
                    }
                    MochiListSliderRow(
                        value = vibrance,
                        onValueChange = { v ->
                            val snapped = ((v / 0.05f).roundToInt().coerceIn(0, 20)) * 0.05f
                            vibrance = snapped
                            OpenIspSettings.setVibrance(ctx, snapped)
                        },
                        valueRange = 0f..1f,
                        steps = 19,
                        title = "全局自然饱和度（Vibrance）",
                        valueText = vibTag,
                        supportingText = "作用于拍照、实况与视频（步进 0.05）：优先提振低饱和色彩、保护肤色并严格锁定色域边缘零色偏。",
                    )
                    SegmentedRowContainer(
                        selectedIndex = nearestFloatIndex(VIBRANCE_PRESETS, vibrance),
                        items = VIBRANCE_LABELS,
                        onSelect = { idx ->
                            val v = VIBRANCE_PRESETS[idx]
                            vibrance = v
                            OpenIspSettings.setVibrance(ctx, v)
                        },
                    )

                    LabeledSegmentBlock(
                        icon = "contrast",
                        title = "测光与显影反差策略",
                        subtitle = "全局 ROI 仅作单一全局增益、关闭局部暗部提亮；旧基线保留用于 A/B 对照。",
                        items = EXP_POLICY_LABELS,
                        selectedIndex = if (expPolicy == 1) 1 else 0,
                        onSelect = { idx ->
                            expPolicy = idx
                            OpenIspSettings.setExpPolicy(ctx, idx)
                        },
                    )
                    MochiListSliderRow(
                        value = liveVideoGain,
                        onValueChange = { v ->
                            val snapped = ((v / 0.02f).roundToInt().coerceIn(15, 45)) * 0.02f
                            liveVideoGain = snapped
                            OpenIspSettings.setLiveVideoGain(ctx, snapped)
                        },
                        valueRange = 0.30f..0.90f,
                        steps = 29,
                        title = "实况视频亮度系数（标定）",
                        valueText = String.format(Locale.US, "%.2f×", liveVideoGain),
                        supportingText = "调节实况 HLG10 视频亮度（0.30–0.90，步进 0.02，默认 0.56），滑至与静态封面一致后反馈数值即可固化。",
                    )
                }

                // ================= Section 3: 多帧合成与 NPU 降噪 =================
                MochiListSection(header = "多帧合成与 NPU 降噪") {
                    LabeledSegmentBlock(
                        icon = "layers",
                        title = "连拍帧数",
                        subtitle = "自动模式按 ISO 动态选择 4/6/8 帧（超广角极暗光自动增至 10–12 帧）。",
                        items = FRAME_LABELS,
                        selectedIndex = FRAME_VALUES.indexOfFirst { it == burstFrames }.coerceAtLeast(0),
                        onSelect = { idx ->
                            val f = FRAME_VALUES[idx]
                            burstFrames = f
                            OpenIspSettings.setBurstFrames(ctx, f)
                        },
                    )

                    LabeledSegmentBlock(
                        icon = "cpu",
                        title = "NPU 降噪残差混合（α）",
                        subtitle = "自适应按 ELD 信噪比与运动度混合，保留真实微纹理防止塑料感；全 AI 强制 α=1.0。",
                        items = ALPHA_LABELS,
                        selectedIndex = if (fullAiAlpha) 1 else 0,
                        onSelect = { idx ->
                            val full = (idx == 1)
                            fullAiAlpha = full
                            OpenIspSettings.setFullAiAlpha(ctx, full)
                        },
                    )
                }

                // ================= Section 3.5: 视频录制（10-bit HLG10） =================
                MochiListSection(header = "视频录制（10-bit HLG10）") {
                    val brTag = when (videoBitrateMbps) {
                        180 -> "180 Mbps 推荐"
                        240 -> "240 Mbps 极限"
                        else -> "$videoBitrateMbps Mbps"
                    }
                    MochiListSliderRow(
                        value = videoBitrateMbps.toFloat(),
                        onValueChange = { v ->
                            val snapped = ((v / 10f).roundToInt().coerceIn(2, 24)) * 10
                            videoBitrateMbps = snapped
                            OpenIspSettings.setVideoBitrateMbps(ctx, snapped)
                        },
                        valueRange = 20f..240f,
                        steps = 21,
                        title = "视频编码码率（HEVC Main 10）",
                        valueText = brTag,
                        supportingText = "范围 20–240 Mbps（步进 10M）：码率越高暗部颗粒与高频细节越扎实；默认 180 Mbps。",
                    )
                    SegmentedRowContainer(
                        selectedIndex = nearestIntIndex(VIDEO_BITRATE_PRESETS, videoBitrateMbps),
                        items = VIDEO_BITRATE_LABELS,
                        onSelect = { idx ->
                            val mbps = VIDEO_BITRATE_PRESETS[idx]
                            videoBitrateMbps = mbps
                            OpenIspSettings.setVideoBitrateMbps(ctx, mbps)
                        },
                    )

                    LabeledSegmentBlock(
                        icon = "video",
                        title = "视频防抖策略",
                        subtitle = "纯光学 OIS 零画面裁切、解析度最高；开启电子防抖可增强手持行走稳定性。",
                        items = VIDEO_EIS_LABELS,
                        selectedIndex = if (videoEis) 1 else 0,
                        onSelect = { idx ->
                            val eis = (idx == 1)
                            videoEis = eis
                            OpenIspSettings.setVideoEis(ctx, eis)
                        },
                    )
                }

                // ================= Section 4: 界面与工程选项 =================
                MochiListSection(header = "界面与工程选项") {
                    LabeledSegmentBlock(
                        icon = "image",
                        title = "默认相册",
                        subtitle = "点击左下角缩略图时默认调用的相册应用（若未安装则自动回退系统默认）。",
                        items = GALLERY_APP_LABELS,
                        selectedIndex = if (galleryApp == OpenIspSettings.GALLERY_SYSTEM) 1 else 0,
                        onSelect = { idx ->
                            val target = if (idx == 1) OpenIspSettings.GALLERY_SYSTEM else OpenIspSettings.GALLERY_GOOGLE_PHOTOS
                            galleryApp = target
                            OpenIspSettings.setGalleryApp(ctx, target)
                        },
                    )

                    MochiListRow(
                        title = "双轴水平仪",
                        subtitle = "水平与俯仰极简辅助线，端平自动哈苏橙吸附并轻震。",
                        leading = { SettingsIcon("compass") },
                        trailing = {
                            MochiSwitch(
                                checked = showLevel,
                                onCheckedChange = {
                                    showLevel = it
                                    OpenIspSettings.setShowLevel(ctx, it)
                                },
                            )
                        },
                    )

                    MochiListRow(
                        title = "显示工程调试 HUD",
                        subtitle = "在取景器下方显示完整预览模式、对焦距离与队列深度。",
                        leading = { SettingsIcon("activity") },
                        trailing = {
                            MochiSwitch(
                                checked = showEngHud,
                                onCheckedChange = {
                                    showEngHud = it
                                    OpenIspSettings.setShowEngHud(ctx, it)
                                },
                            )
                        },
                    )
                }

                // ================= Reset Section =================
                MochiListSection {
                    MochiListButton(
                        text = "恢复全部默认设置",
                        onClick = { showResetDialog = true },
                        destructive = true,
                    )
                }
            }
        }

        MochiConfirmationDialog(
            visible = showResetDialog,
            onDismissRequest = { showResetDialog = false },
            title = "恢复全部默认设置",
            message = "将 JPEG 质量（Q92）、HDR 余量（2.3 EV）、自然白平衡（0.50）、全局 ROI 测光、连拍帧数（自动）及 27MP 超分全部重置为出厂推荐值？",
            actions = persistentListOf(
                MochiDialogAction(
                    label = "恢复默认",
                    role = MochiDialogActionRole.Destructive,
                    onClick = {
                        OpenIspSettings.resetAllToDefaults(ctx)
                        jpegQuality = OpenIspSettings.getJpegQuality(ctx)
                        saveDng = OpenIspSettings.getSaveDng(ctx)
                        mfsr15x = OpenIspSettings.getMfsr15x(ctx)
                        hdrHeadroom = OpenIspSettings.getHdrHeadroom(ctx)
                        wbMode = OpenIspSettings.getWbMode(ctx)
                        wbStrength = OpenIspSettings.getWbStrength(ctx)
                        vibrance = OpenIspSettings.getVibrance(ctx)
                        expPolicy = OpenIspSettings.getExpPolicy(ctx)
                        burstFrames = OpenIspSettings.getBurstFrames(ctx)
                        fullAiAlpha = OpenIspSettings.getFullAiAlpha(ctx)
                        showEngHud = OpenIspSettings.getShowEngHud(ctx)
                        showLevel = OpenIspSettings.getShowLevel(ctx)
                        videoBitrateMbps = OpenIspSettings.getVideoBitrateMbps(ctx)
                        videoEis = OpenIspSettings.getVideoEis(ctx)
                        galleryApp = OpenIspSettings.getGalleryApp(ctx)
                        showResetDialog = false
                        Toast.makeText(ctx, "已恢复全部默认设置", Toast.LENGTH_SHORT).show()
                    },
                ),
                MochiDialogAction(
                    label = "取消",
                    role = MochiDialogActionRole.Cancel,
                    onClick = { showResetDialog = false },
                ),
            ),
        )
    }
}

@Composable
private fun SettingsIcon(name: String) {
    MochiLucideIcon(
        name = name,
        modifier = Modifier.size(20.dp),
        tint = OpenIspPalette.LightInk,
    )
}

@Composable
private fun SegmentedRowContainer(
    selectedIndex: Int,
    items: ImmutableList<String>,
    enabled: Boolean = true,
    onSelect: (Int) -> Unit,
) {
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 10.dp),
    ) {
        MochiSegmentedControl(
            selectedIndex = selectedIndex.coerceIn(0, items.lastIndex),
            onSelect = onSelect,
            items = items,
            modifier = Modifier.fillMaxWidth(),
            enabled = enabled,
        )
    }
}

@Composable
private fun LabeledSegmentBlock(
    icon: String,
    title: String,
    subtitle: String,
    items: ImmutableList<String>,
    selectedIndex: Int,
    onSelect: (Int) -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 12.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            SettingsIcon(icon)
            Spacer(modifier = Modifier.width(10.dp))
            BasicText(
                text = title,
                style = TextStyle(
                    color = OpenIspPalette.LightInk,
                    fontSize = 15.sp,
                    fontWeight = FontWeight.SemiBold,
                ),
            )
        }
        Spacer(modifier = Modifier.height(4.dp))
        BasicText(
            text = subtitle,
            style = TextStyle(
                color = OpenIspPalette.LightSubtleInk,
                fontSize = 12.sp,
                lineHeight = 16.sp,
            ),
        )
        Spacer(modifier = Modifier.height(10.dp))
        MochiSegmentedControl(
            selectedIndex = selectedIndex.coerceIn(0, items.lastIndex),
            onSelect = onSelect,
            items = items,
            modifier = Modifier.fillMaxWidth(),
        )
    }
}

private fun nearestIntIndex(arr: IntArray, target: Int): Int {
    var best = 0
    var bestDiff = Int.MAX_VALUE
    for (i in arr.indices) {
        val d = abs(arr[i] - target)
        if (d < bestDiff) {
            bestDiff = d
            best = i
        }
    }
    return best
}

private fun nearestFloatIndex(arr: FloatArray, target: Float): Int {
    var best = 0
    var bestDiff = Float.MAX_VALUE
    for (i in arr.indices) {
        val d = abs(arr[i] - target)
        if (d < bestDiff) {
            bestDiff = d
            best = i
        }
    }
    return best
}
