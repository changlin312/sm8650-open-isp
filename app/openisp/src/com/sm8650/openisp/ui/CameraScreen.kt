package com.sm8650.openisp.ui

import android.graphics.Bitmap
import android.view.HapticFeedbackConstants
import android.view.View
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.platform.LocalViewConfiguration
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.sm8650.openisp.camera.Camera2Controller
import com.sm8650.openisp.camera.ExposureControlState
import com.sm8650.openisp.ui.theme.OpenIspPalette
import com.sm8650.openisp.ui.theme.OpenIspTheme
import kotlinx.collections.immutable.persistentListOf
import ui.feice.mochi.basic.MochiButton
import ui.feice.mochi.basic.MochiButtonStyle
import ui.feice.mochi.basic.MochiChip
import ui.feice.mochi.basic.MochiIconButton
import ui.feice.mochi.basic.MochiSegmentedControl
import ui.feice.mochi.basic.MochiSegmentedDefaults
import ui.feice.mochi.basic.MochiSlider
import ui.feice.mochi.icons.MochiLucideIcon
import ui.feice.mochi.theme.MochiTheme
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.roundToInt

class CameraUiState {
    var saveDng by mutableStateOf(false)
    var wbMode by mutableIntStateOf(0)
    var mfsrEnabled by mutableStateOf(true)
    var mfsrEffective by mutableStateOf(true)
    var hdrHeadroom by mutableFloatStateOf(2.3f)
    var jpegQuality by mutableIntStateOf(92)
    var showEngHud by mutableStateOf(false)
    var showLevel by mutableStateOf(true)
    var engHudLine by mutableStateOf("[...] | 1.0x | ISO - | - | Q:0/2")

    var activeCameraId by mutableStateOf(Camera2Controller.CAM_MAIN)
    var currentZoom by mutableFloatStateOf(1.0f)
    var minZoom by mutableFloatStateOf(1.0f)
    var maxZoom by mutableFloatStateOf(8.0f)
    var liveIszActive by mutableStateOf(false)

    var liveIso by mutableIntStateOf(100)
    var liveExpNs by mutableStateOf(10_000_000L)
    var liveFocusDist by mutableFloatStateOf(0f)

    var isoLocked by mutableStateOf(false)
    var manualIso by mutableIntStateOf(100)
    var isoStops by mutableStateOf(ExposureControlState.ISO_STOPS)

    var shutterLocked by mutableStateOf(false)
    var manualExpNs by mutableStateOf(10_000_000L)
    var shutterStops by mutableStateOf(ExposureControlState.SHUTTER_STOPS_NS)

    var evLocked by mutableStateOf(false)
    var manualEv by mutableFloatStateOf(0.0f)

    var activeDrawer by mutableIntStateOf(0) // 0=NONE, 1=ISO, 2=SHUTTER, 3=EV
    var shutterReady by mutableStateOf(false)
    var inFlight by mutableIntStateOf(0)
    var maxInFlight by mutableIntStateOf(2)
    var statusText by mutableStateOf("Initializing OpenCL + QNN HTP v75...")
    var thumbBitmap by mutableStateOf<Bitmap?>(null)
    var cameraMode by mutableIntStateOf(0) // 0=PHOTO, 1=NATIVE_VIDEO, 2=RAW_VIDEO
    var isVideoRecording by mutableStateOf(false)
    var videoRecElapsedMs by mutableStateOf(0L)
    var videoBitrateMbps by mutableIntStateOf(180)
    var rawVideoFps by mutableIntStateOf(30)
    var rawOpenGate by mutableStateOf(true)
    var rawVideoHdrHlg by mutableStateOf(true)
    var indicatorState by mutableIntStateOf(0) // 0=IDLE, 1=CAPTURING_RAW, 2=PROCESSING, 3=RECORDING, 4=SAVED, 5=ERROR
}

interface CameraUiCallbacks {
    fun onToggleRaw()
    fun onCycleWb()
    fun onToggleMfsr()
    fun onCycleHdr()
    fun onToggleRawVideoFps()
    fun onToggleRawOpenGate()
    fun onToggleRawVideoHdr()
    fun onOpenSettings()
    fun onSelectRearPreset(index: Int)
    fun onSelectFrontPreset(index: Int)
    fun onZoomNormalizedChanged(t: Float)
    fun onFlipCamera()
    fun onToggleDrawer(drawer: Int)
    fun onUnlockParam(drawer: Int)
    fun onResetAllExposure()
    fun onProStopIndexChanged(drawer: Int, stopIndex: Int)
    fun onShutterClick()
    fun onThumbClick()
    fun onSelectMode(mode: Int)
}

object CameraScreenHost {
    @JvmStatic
    fun attach(
        activity: ComponentActivity,
        viewfinderView: View,
        state: CameraUiState,
        callbacks: CameraUiCallbacks,
    ) {
        activity.setContent {
            OpenIspTheme(darkTheme = true) {
                CameraScreen(
                    viewfinderView = viewfinderView,
                    state = state,
                    callbacks = callbacks,
                )
            }
        }
    }
}

private val REAR_LENS_LABELS = persistentListOf("0.7×", "1×", "2×", "5×")
private val FRONT_LENS_LABELS = persistentListOf("1×", "1.5×", "2×")

private val SurfacePill = Color(0xFF18181C)
private val SurfacePillActive = Color(0xFF231914)
private val BorderSubtle = Color(0xFF2B2B31)
private val TextPrimary = Color(0xFFF5F5F7)
private val TextMuted = Color(0xFF8E9098)

@Composable
private fun CameraScreen(
    viewfinderView: View,
    state: CameraUiState,
    callbacks: CameraUiCallbacks,
) {
    var draggingZoomText by remember { mutableStateOf<String?>(null) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(OpenIspPalette.DarkCanvas)
            .statusBarsPadding()
            .navigationBarsPadding(),
    ) {
        // ================= Top Bar =================
        TopCameraBar(state = state, callbacks = callbacks)

        // ================= 4:3 Viewfinder =================
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .background(Color.Black),
            contentAlignment = Alignment.Center,
        ) {
            val isVideoLike = (state.cameraMode == 1 || state.cameraMode == 2)
            val is16x9 = (state.cameraMode == 1) || (state.cameraMode == 2 && !state.rawOpenGate)
            val vfAspect = if (is16x9) 9f / 16f else 3f / 4f
            Box(
                modifier = Modifier
                    .aspectRatio(vfAspect, matchHeightConstraintsFirst = is16x9),
                contentAlignment = Alignment.Center,
            ) {
                AndroidView(
                    factory = { viewfinderView },
                    modifier = Modifier.fillMaxSize(),
                )
                ViewfinderFrameMarks(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(14.dp),
                )
                SpiritLevelOverlay(
                    enabled = state.showLevel,
                    modifier = Modifier.fillMaxSize(),
                )
                if (isVideoLike && state.isVideoRecording) {
                    val totalSec = (state.videoRecElapsedMs / 1000L).coerceAtLeast(0L)
                    val mm = totalSec / 60L
                    val ss = totalSec % 60L
                    val timeText = String.format(Locale.US, "%02d:%02d", mm, ss)
                    val modeTag = if (state.cameraMode == 2) {
                        val uwPrefix = if (Camera2Controller.CAM_UW == state.activeCameraId) "UW · " else ""
                        val dynLabel = if (state.rawVideoHdrHlg) "HLG" else "SDR"
                        if (state.rawOpenGate) {
                            "${uwPrefix}OG 4:3 · $dynLabel · ${state.videoBitrateMbps}M"
                        } else {
                            "${uwPrefix}4K${state.rawVideoFps} $dynLabel · ${state.videoBitrateMbps}M"
                        }
                    } else {
                        "快速 4K60 HLG · ${state.videoBitrateMbps}M"
                    }
                    Row(
                        modifier = Modifier
                            .align(Alignment.TopCenter)
                            .padding(top = 14.dp)
                            .clip(RoundedCornerShape(14.dp))
                            .background(Color(0xCC121216))
                            .border(1.dp, Color(0x66E53935), RoundedCornerShape(14.dp))
                            .padding(horizontal = 12.dp, vertical = 5.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(7.dp),
                    ) {
                        Box(
                            modifier = Modifier
                                .size(8.dp)
                                .clip(CircleShape)
                                .background(Color(0xFFE53935)),
                        )
                        BasicText(
                            text = "$timeText · $modeTag",
                            style = TextStyle(
                                color = TextPrimary,
                                fontSize = 11.5.sp,
                                fontWeight = FontWeight.SemiBold,
                                fontFamily = FontFamily.Monospace,
                            ),
                        )
                    }
                }
            }
        }

        // ================= Calm Telemetry / Engineering HUD =================
        val isFrontCam = Camera2Controller.CAM_FRONT == state.activeCameraId
        val isUwCam = !isFrontCam && Camera2Controller.CAM_UW == state.activeCameraId
        val zCur = state.currentZoom
        val isAtExactPreset = if (isFrontCam) {
            abs(zCur - 1.0f) <= 0.05f || abs(zCur - 1.5f) <= 0.05f || abs(zCur - 2.0f) <= 0.05f
        } else {
            (isUwCam && zCur <= 1.05f) ||
                (!isUwCam && (abs(zCur - 1.0f) <= 0.05f || abs(zCur - 2.0f) <= 0.05f || abs(zCur - 5.0f) <= 0.05f))
        }
        val topRightZoomText = draggingZoomText ?: if (!isAtExactPreset) {
            String.format(Locale.US, "%.1f×", zCur)
        } else {
            null
        }
        TelemetryStrip(state = state, draggingZoomText = topRightZoomText)

        // ================= Bottom Control Deck =================
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(OpenIspPalette.DarkCanvas)
                .padding(horizontal = 14.dp, vertical = 6.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            // 1. Unified focal length capsule: tap preset or slide continuously
            LensControlRow(
                state = state,
                callbacks = callbacks,
                onDraggingZoomTextChanged = { draggingZoomText = it },
            )

            Spacer(modifier = Modifier.height(8.dp))

            // 2. Pro exposure pills (ISO | S | EV | AUTO)
            ProExposureBar(state = state, callbacks = callbacks)

            // 3. Expandable Hasselblad precision tick dial drawer
            AnimatedVisibility(
                visible = state.activeDrawer != 0,
                enter = expandVertically(spring(dampingRatio = 0.75f, stiffness = Spring.StiffnessMediumLow)) + fadeIn(),
                exit = shrinkVertically() + fadeOut(),
            ) {
                ProDialDrawer(state = state, callbacks = callbacks)
            }

            Spacer(modifier = Modifier.height(10.dp))

            // 4. Minimal Photo / Video mode strip
            ModeSwitchRow(
                mode = state.cameraMode,
                onSelect = callbacks::onSelectMode,
            )

            Spacer(modifier = Modifier.height(10.dp))

            // 5. Bottom Shutter Row: Thumbnail | Hasselblad Shutter | Flip Camera
            ShutterRow(state = state, callbacks = callbacks)

            // 6. Quiet status line (only prominent while busy/init)
            if (state.statusText.isNotBlank()) {
                Spacer(modifier = Modifier.height(4.dp))
                BasicText(
                    text = state.statusText,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    style = TextStyle(
                        color = TextMuted,
                        fontSize = 10.5.sp,
                        fontFamily = FontFamily.Monospace,
                    ),
                )
            }
        }
    }
}

@Composable
private fun TopCameraBar(
    state: CameraUiState,
    callbacks: CameraUiCallbacks,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Row(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            if (state.cameraMode == 3) {
                TopChip(
                    label = "4:3 实况",
                    active = true,
                    onClick = {},
                )
                TopChip(
                    label = "12M HLG10",
                    active = true,
                    onClick = {},
                )
                TopChip(
                    label = if (state.wbMode == 0) "WB 自然" else "WB 还原",
                    active = state.wbMode == 0,
                    onClick = callbacks::onCycleWb,
                )
                TopChip(
                    label = if (state.hdrHeadroom > 0.01f) {
                        String.format(Locale.US, "HDR %.1f", state.hdrHeadroom)
                    } else {
                        "SDR"
                    },
                    active = state.hdrHeadroom > 0.01f,
                    onClick = callbacks::onCycleHdr,
                )
            } else if (state.cameraMode == 2) {
                TopChip(
                    label = if (state.rawOpenGate) "4:3 OG" else "16:9 4K",
                    active = state.rawOpenGate,
                    onClick = callbacks::onToggleRawOpenGate,
                )
                TopChip(
                    label = if (state.wbMode == 0) "WB 自然" else "WB 还原",
                    active = state.wbMode == 0,
                    onClick = callbacks::onCycleWb,
                )
                TopChip(
                    label = if (state.rawVideoHdrHlg) "HLG10" else "SDR",
                    active = state.rawVideoHdrHlg,
                    onClick = callbacks::onToggleRawVideoHdr,
                )
            } else if (state.cameraMode == 1) {
                TopChip(
                    label = "4K60",
                    active = true,
                    onClick = {},
                )
                TopChip(
                    label = "ISP 直出",
                    active = true,
                    onClick = {},
                )
                TopChip(
                    label = "HLG10",
                    active = true,
                    onClick = {},
                )
            } else {
                TopChip(
                    label = if (state.saveDng) "RAW" else "JPG",
                    active = state.saveDng,
                    onClick = callbacks::onToggleRaw,
                )
                TopChip(
                    label = if (state.wbMode == 0) "WB 自然" else "WB 还原",
                    active = state.wbMode == 0,
                    onClick = callbacks::onCycleWb,
                )
                TopChip(
                    label = if (state.mfsrEffective) "27M" else "12M",
                    active = state.mfsrEffective,
                    onClick = callbacks::onToggleMfsr,
                )
                TopChip(
                    label = if (state.hdrHeadroom > 0.01f) {
                        String.format(Locale.US, "HDR %.1f", state.hdrHeadroom)
                    } else {
                        "SDR"
                    },
                    active = state.hdrHeadroom > 0.01f,
                    onClick = callbacks::onCycleHdr,
                )
            }
        }

        // Crisp Lucide settings button using genuine mochi-compose dark Tonal style
        MochiIconButton(
            onClick = callbacks::onOpenSettings,
            style = MochiButtonStyle.Tonal,
            size = 36.dp,
        ) {
            MochiLucideIcon(
                name = "settings",
                modifier = Modifier.size(18.dp),
                tint = MochiTheme.colorScheme.onSurface,
            )
        }
    }
}

@Composable
private fun TopChip(
    label: String,
    active: Boolean,
    onClick: () -> Unit,
) {
    MochiChip(
        label = label,
        selected = active,
        onClick = onClick,
    )
}

@Composable
private fun ViewfinderFrameMarks(modifier: Modifier = Modifier) {
    Canvas(modifier = modifier) {
        val len = 14.dp.toPx()
        val stroke = 1.25.dp.toPx()
        val c = Color.White.copy(alpha = 0.28f)
        val w = size.width
        val h = size.height
        // Top-left
        drawLine(c, Offset(0f, 0f), Offset(len, 0f), stroke)
        drawLine(c, Offset(0f, 0f), Offset(0f, len), stroke)
        // Top-right
        drawLine(c, Offset(w - len, 0f), Offset(w, 0f), stroke)
        drawLine(c, Offset(w, 0f), Offset(w, len), stroke)
        // Bottom-left
        drawLine(c, Offset(0f, h - len), Offset(0f, h), stroke)
        drawLine(c, Offset(0f, h), Offset(len, h), stroke)
        // Bottom-right
        drawLine(c, Offset(w - len, h), Offset(w, h), stroke)
        drawLine(c, Offset(w, h - len), Offset(w, h), stroke)
    }
}

@Composable
private fun TelemetryStrip(
    state: CameraUiState,
    draggingZoomText: String? = null,
) {
    val text = if (state.showEngHud) {
        state.engHudLine
    } else {
        val focal = when {
            Camera2Controller.CAM_UW == state.activeCameraId -> "${(15f * state.currentZoom).roundToInt()}mm"
            Camera2Controller.CAM_FRONT == state.activeCameraId -> "FRONT"
            else -> "${(23f * state.currentZoom).roundToInt()}mm"
        }
        val iso = if (state.isoLocked) state.manualIso else state.liveIso
        val exp = if (state.shutterLocked) state.manualExpNs else state.liveExpNs
        val isz = if (state.liveIszActive && Camera2Controller.CAM_MAIN == state.activeCameraId) " · ISZ" else ""
        val q = if (state.inFlight > 0) " · Q${state.inFlight}/${state.maxInFlight}" else ""
        "$focal$isz  ·  ${ExposureControlState.formatShutter(exp)}  ·  ISO $iso$q"
    }

    val (ledColor, ledLabel, isPulsing) = when (state.indicatorState) {
        1 -> Triple(OpenIspPalette.HasselbladOrange, "RAW", true)    // Capturing RAW frames
        2 -> Triple(Color(0xFF38BDF8), "PROC", true)                 // Background GPU+NPU processing
        3 -> Triple(Color(0xFFEF4444), "REC", true)                  // Recording video
        4 -> Triple(Color(0xFF22C55E), "SAVED", false)               // Saved to gallery
        5 -> Triple(Color(0xFFF43F5E), "ERR", true)                  // Error
        6 -> Triple(OpenIspPalette.HasselbladOrange, "LIVE", true)   // Recording 1.5s Live post-roll
        else -> Triple(Color(0xFF3A3B42), "", false)                 // Idle / Ready
    }
    val dotAlpha = if (isPulsing) {
        val pulse = rememberInfiniteTransition(label = "ledPulse")
        val anim by pulse.animateFloat(
            initialValue = 0.35f,
            targetValue = 1.0f,
            animationSpec = infiniteRepeatable(
                animation = tween(durationMillis = 520),
                repeatMode = RepeatMode.Reverse,
            ),
            label = "ledAlpha",
        )
        anim
    } else {
        1.0f
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .background(Color(0xFF0E0E10))
            .padding(horizontal = 12.dp, vertical = 5.dp),
    ) {
        Row(
            modifier = Modifier.align(Alignment.Center),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center,
        ) {
            // Non-blocking camera-body status LED indicator
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(5.dp),
            ) {
                Box(
                    modifier = Modifier
                        .size(7.dp)
                        .clip(CircleShape)
                        .background(ledColor.copy(alpha = dotAlpha)),
                )
                if (ledLabel.isNotEmpty()) {
                    BasicText(
                        text = ledLabel,
                        style = TextStyle(
                            color = ledColor,
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold,
                            fontFamily = FontFamily.Monospace,
                        ),
                    )
                }
            }
            Spacer(modifier = Modifier.width(8.dp))
            BasicText(
                text = text,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                style = TextStyle(
                    color = Color(0xFFA0A3AC),
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    fontFeatureSettings = "tnum",
                ),
            )
        }
        if (draggingZoomText != null) {
            BasicText(
                text = draggingZoomText,
                modifier = Modifier
                    .align(Alignment.CenterEnd)
                    .padding(end = 2.dp),
                style = TextStyle(
                    color = OpenIspPalette.HasselbladOrange,
                    fontSize = 11.5.sp,
                    fontWeight = FontWeight.Bold,
                    fontFamily = FontFamily.Monospace,
                    fontFeatureSettings = "tnum",
                ),
            )
        }
    }
}

private fun lerpLog(a: Float, b: Float, t: Float): Float {
    val safeA = a.coerceAtLeast(0.01f).toDouble()
    val safeB = b.coerceAtLeast(safeA.toFloat()).toDouble()
    return (safeA * (safeB / safeA).pow(t.coerceIn(0f, 1f).toDouble())).toFloat()
}

private fun posToZoom(pos: Float, isFront: Boolean, minZ: Float, maxZ: Float): Float {
    val p = pos.coerceIn(0f, 1f)
    val z = if (isFront) {
        when {
            p <= 1f / 6f -> 1.0f
            p <= 0.5f -> lerpLog(1.0f, 1.5f, (p - 1f / 6f) / (1f / 3f))
            p <= 5f / 6f -> lerpLog(1.5f, 2.0f, (p - 0.5f) / (1f / 3f))
            else -> lerpLog(2.0f, maxZ.coerceAtLeast(2.0f), (p - 5f / 6f) / (1f / 6f))
        }
    } else {
        when {
            p <= 0.375f -> 1.0f
            p <= 0.625f -> lerpLog(1.0f, 2.0f, (p - 0.375f) / 0.25f)
            p <= 0.875f -> lerpLog(2.0f, 5.0f, (p - 0.625f) / 0.25f)
            else -> lerpLog(5.0f, maxZ.coerceAtLeast(5.0f), (p - 0.875f) / 0.125f)
        }
    }
    return z.coerceIn(minZ, maxZ)
}

private fun zoomToPos(zoom: Float, isFront: Boolean, isUw: Boolean, minZ: Float, maxZ: Float): Float {
    val z = zoom.coerceIn(minZ, maxZ).toDouble()
    val p = if (isFront) {
        when {
            z <= 1.0 -> 1.0 / 6.0
            z <= 1.5 -> 1.0 / 6.0 + (1.0 / 3.0) * (ln(z) / ln(1.5))
            z <= 2.0 -> 0.5 + (1.0 / 3.0) * (ln(z / 1.5) / ln(2.0 / 1.5))
            else -> {
                val top = maxZ.coerceAtLeast(2.01f).toDouble()
                5.0 / 6.0 + (1.0 / 6.0) * (ln(z / 2.0) / ln(top / 2.0))
            }
        }
    } else {
        when {
            isUw -> 0.125
            z <= 1.0 -> 0.375
            z <= 2.0 -> 0.375 + 0.25 * (ln(z) / ln(2.0))
            z <= 5.0 -> 0.625 + 0.25 * (ln(z / 2.0) / ln(2.5))
            else -> {
                val top = maxZ.coerceAtLeast(5.01f).toDouble()
                0.875 + 0.125 * (ln(z / 5.0) / ln(top / 5.0))
            }
        }
    }
    return p.toFloat().coerceIn(0f, 1f)
}

private fun zoomToNorm(zoom: Float, minZ: Float, maxZ: Float): Float {
    val safeMin = minZ.coerceAtLeast(0.1f)
    val ratio = (maxZ / safeMin).coerceAtLeast(1.01f)
    return (ln((zoom.coerceIn(safeMin, maxZ) / safeMin).toDouble()) / ln(ratio.toDouble()))
        .toFloat()
        .coerceIn(0f, 1f)
}

@Composable
private fun LensControlRow(
    state: CameraUiState,
    callbacks: CameraUiCallbacks,
    onDraggingZoomTextChanged: (String?) -> Unit = {},
) {
    val isFront = Camera2Controller.CAM_FRONT == state.activeCameraId
    val isUw = !isFront && Camera2Controller.CAM_UW == state.activeCameraId
    val baseLabels = if (isFront) FRONT_LENS_LABELS else REAR_LENS_LABELS
    val segCount = baseLabels.size
    val halfSeg = 0.5f / segCount.toFloat()

    val minZ = state.minZoom.coerceAtLeast(0.1f)
    val maxZ = state.maxZoom.coerceAtLeast(minZ * 1.01f)
    val segColors = MochiSegmentedDefaults.colors()

    var isDragging by remember { mutableStateOf(false) }
    var dragPos by remember { mutableFloatStateOf(if (isFront) 1f / 6f else 0.375f) }
    val settledPos = zoomToPos(state.currentZoom, isFront, isUw, minZ, maxZ)
    val animatedPos by animateFloatAsState(
        targetValue = settledPos,
        animationSpec = spring(dampingRatio = 0.78f, stiffness = Spring.StiffnessMediumLow),
        label = "zoomThumbPos",
    )
    val activePos = if (isDragging) dragPos else animatedPos
    val clampedCenter = activePos.coerceIn(halfSeg, 1f - halfSeg)

    val view = LocalView.current
    val touchSlop = LocalViewConfiguration.current.touchSlop
    val latestIsFront by rememberUpdatedState(isFront)
    val latestIsUw by rememberUpdatedState(isUw)
    val latestSegCount by rememberUpdatedState(segCount)
    val latestMinZ by rememberUpdatedState(minZ)
    val latestMaxZ by rememberUpdatedState(maxZ)
    val latestCallbacks by rememberUpdatedState(callbacks)
    val latestOnDraggingZoomTextChanged by rememberUpdatedState(onDraggingZoomTextChanged)

    BoxWithConstraints(
        modifier = Modifier
            .fillMaxWidth()
            .height(40.dp)
            .clip(CircleShape)
            .background(segColors.track)
            .pointerInput(Unit) {
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    val barWidth = size.width.toFloat().coerceAtLeast(1f)
                    val downX = down.position.x
                    var dragged = false
                    var lastTenth = -1

                    try {
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == down.id } ?: break
                            if (!change.pressed) {
                                if (!dragged) {
                                    val count = latestSegCount
                                    val idx = ((downX / barWidth) * count).toInt().coerceIn(0, count - 1)
                                    view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                                    if (latestIsFront) {
                                        latestCallbacks.onSelectFrontPreset(idx)
                                    } else {
                                        latestCallbacks.onSelectRearPreset(idx)
                                    }
                                } else if (!latestIsFront) {
                                    if (dragPos < 0.25f && !latestIsUw) {
                                        latestCallbacks.onSelectRearPreset(0)
                                    } else if (dragPos >= 0.25f && latestIsUw) {
                                        val zEnd = posToZoom(dragPos, false, latestMinZ, latestMaxZ)
                                        latestCallbacks.onSelectRearPreset(1)
                                        latestCallbacks.onZoomNormalizedChanged(
                                            zoomToNorm(zEnd, latestMinZ, latestMaxZ)
                                        )
                                    }
                                }
                                change.consume()
                                break
                            }

                            if (!dragged && abs(change.position.x - downX) > touchSlop) {
                                dragged = true
                                isDragging = true
                            }
                            if (dragged) {
                                val pos = (change.position.x / barWidth).coerceIn(0f, 1f)
                                dragPos = pos
                                val zNow = posToZoom(pos, latestIsFront, latestMinZ, latestMaxZ)
                                val tenth = if (!latestIsFront && pos < 0.25f) 7 else (zNow * 10f).roundToInt()
                                if (tenth != lastTenth) {
                                    lastTenth = tenth
                                    view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                                }
                                if (latestIsFront || pos >= 0.25f) {
                                    latestCallbacks.onZoomNormalizedChanged(
                                        zoomToNorm(zNow, latestMinZ, latestMaxZ)
                                    )
                                }
                                latestOnDraggingZoomTextChanged(
                                    if (!latestIsFront && pos < 0.25f) {
                                        "0.7×"
                                    } else {
                                        String.format(Locale.US, "%.1f×", zNow)
                                    }
                                )
                                change.consume()
                            }
                        }
                    } finally {
                        isDragging = false
                        latestOnDraggingZoomTextChanged(null)
                    }
                }
            },
    ) {
        val innerPadding = 3.dp
        val innerWidth = maxWidth - innerPadding * 2
        val thumbWidth = innerWidth / segCount
        val thumbOffsetX = innerWidth * (clampedCenter - halfSeg)

        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding),
        ) {
            // Free-sliding Mochi thumb: glides to presets on tap, rests at exact continuous zoom on slide
            Box(
                modifier = Modifier
                    .offset(x = thumbOffsetX)
                    .width(thumbWidth)
                    .fillMaxSize()
                    .clip(CircleShape)
                    .background(segColors.thumb),
            )

            // Fixed preset labels matching MochiSegmentedControl typography
            Row(
                modifier = Modifier.fillMaxSize(),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                baseLabels.forEachIndexed { idx, label ->
                    val segCenter = (idx + 0.5f) / segCount.toFloat()
                    val covered = abs(clampedCenter - segCenter) < halfSeg
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxSize(),
                        contentAlignment = Alignment.Center,
                    ) {
                        BasicText(
                            text = label,
                            maxLines = 1,
                            style = TextStyle(
                                color = if (covered) segColors.selectedContent else segColors.content,
                                fontSize = 13.sp,
                                fontWeight = if (covered) FontWeight.SemiBold else FontWeight.Medium,
                                fontFeatureSettings = "tnum",
                            ),
                        )
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun ProExposureBar(
    state: CameraUiState,
    callbacks: CameraUiCallbacks,
) {
    val isoVal = if (state.isoLocked) state.manualIso else state.liveIso
    val expVal = if (state.shutterLocked) state.manualExpNs else state.liveExpNs
    val evVal = if (state.evLocked) state.manualEv else 0.0f
    val anyLock = state.isoLocked || state.shutterLocked || state.evLocked

    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(7.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        ProPill(
            prefix = "ISO",
            value = isoVal.toString(),
            locked = state.isoLocked,
            selected = state.activeDrawer == 1,
            modifier = Modifier.weight(1f),
            onClick = { callbacks.onToggleDrawer(1) },
            onLongClick = { if (state.isoLocked) callbacks.onUnlockParam(1) },
        )
        ProPill(
            prefix = "S",
            value = ExposureControlState.formatShutter(expVal),
            locked = state.shutterLocked,
            selected = state.activeDrawer == 2,
            modifier = Modifier.weight(1.08f),
            onClick = { callbacks.onToggleDrawer(2) },
            onLongClick = { if (state.shutterLocked) callbacks.onUnlockParam(2) },
        )
        ProPill(
            prefix = "EV",
            value = ExposureControlState.formatEv(evVal),
            locked = state.evLocked,
            selected = state.activeDrawer == 3,
            modifier = Modifier.weight(0.95f),
            onClick = { callbacks.onToggleDrawer(3) },
            onLongClick = { if (state.evLocked) callbacks.onUnlockParam(3) },
        )

        AnimatedVisibility(visible = anyLock) {
            MochiButton(
                onClick = callbacks::onResetAllExposure,
                style = MochiButtonStyle.Tonal,
                modifier = Modifier.height(36.dp),
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
            ) {
                BasicText(
                    text = "AUTO",
                    style = TextStyle(
                        color = OpenIspPalette.HasselbladOrange,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                    ),
                )
            }
        }
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun ProPill(
    prefix: String,
    value: String,
    locked: Boolean,
    selected: Boolean,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
    onLongClick: () -> Unit,
) {
    val interaction = remember { MutableInteractionSource() }
    val pressed by interaction.collectIsPressedAsState()
    val scale by animateFloatAsState(
        targetValue = if (pressed) 0.94f else 1f,
        animationSpec = spring(dampingRatio = 0.58f, stiffness = Spring.StiffnessMedium),
        label = "proPillScale",
    )
    Row(
        modifier = modifier
            .height(36.dp)
            .scale(scale)
            .clip(CircleShape)
            .background(
                when {
                    selected -> MochiTheme.colorScheme.surfaceContainerHigh
                    locked -> SurfacePillActive
                    else -> MochiTheme.colorScheme.surfaceContainer
                },
            )
            .combinedClickable(
                interactionSource = interaction,
                indication = null,
                onClick = onClick,
                onLongClick = onLongClick,
            )
            .padding(horizontal = 10.dp),
        horizontalArrangement = Arrangement.Center,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        BasicText(
            text = prefix,
            style = TextStyle(
                color = TextMuted,
                fontSize = 11.sp,
                fontWeight = FontWeight.Medium,
            ),
        )
        Spacer(modifier = Modifier.width(4.dp))
        BasicText(
            text = value,
            maxLines = 1,
            style = TextStyle(
                color = if (locked || selected) OpenIspPalette.HasselbladOrange else TextPrimary,
                fontSize = 12.sp,
                fontWeight = FontWeight.SemiBold,
                fontFeatureSettings = "tnum",
            ),
        )
        if (locked) {
            Spacer(modifier = Modifier.width(3.dp))
            MochiLucideIcon(
                name = "lock",
                modifier = Modifier.size(11.dp),
                tint = OpenIspPalette.HasselbladOrange,
            )
        }
    }
}

@Composable
private fun ProDialDrawer(
    state: CameraUiState,
    callbacks: CameraUiCallbacks,
) {
    val drawer = state.activeDrawer
    val (title, valueText, maxIdx, curIdx, isLocked, origin) = when (drawer) {
        1 -> {
            val v = if (state.isoLocked) state.manualIso else state.liveIso
            val idx = nearestIntLog(state.isoStops, v)
            DialSpec("ISO", v.toString(), (state.isoStops.size - 1).coerceAtLeast(1), idx, state.isoLocked, null)
        }
        2 -> {
            val v = if (state.shutterLocked) state.manualExpNs else state.liveExpNs
            val idx = nearestLongLog(state.shutterStops, v)
            DialSpec("快门", ExposureControlState.formatShutter(v), (state.shutterStops.size - 1).coerceAtLeast(1), idx, state.shutterLocked, null)
        }
        else -> {
            val v = if (state.evLocked) state.manualEv else 0.0f
            val idx = ExposureControlState.nearestEvIndex(v)
            DialSpec("EV 补偿", "${ExposureControlState.formatEv(v)} EV", ExposureControlState.EV_STOPS.size - 1, idx, state.evLocked, 12f)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(top = 8.dp)
            .clip(RoundedCornerShape(20.dp))
            .background(MochiTheme.colorScheme.surfaceContainerLow)
            .padding(horizontal = 14.dp, vertical = 12.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                BasicText(
                    text = title,
                    style = TextStyle(color = TextMuted, fontSize = 12.sp, fontWeight = FontWeight.Medium),
                )
                Spacer(modifier = Modifier.width(8.dp))
                BasicText(
                    text = valueText,
                    style = TextStyle(
                        color = OpenIspPalette.HasselbladOrange,
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Bold,
                        fontFeatureSettings = "tnum",
                    ),
                )
            }
            Row(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                if (isLocked) {
                    MochiChip(
                        label = "恢复自动",
                        selected = true,
                        onClick = { callbacks.onUnlockParam(drawer) },
                    )
                }
                MochiIconButton(
                    onClick = { callbacks.onToggleDrawer(drawer) },
                    style = MochiButtonStyle.Text,
                    size = 30.dp,
                ) {
                    MochiLucideIcon(
                        name = "x",
                        modifier = Modifier.size(16.dp),
                        tint = MochiTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        Spacer(modifier = Modifier.height(6.dp))

        // Hasselblad optical tick ruler synced with slider position
        HasselbladTickRuler(
            fraction = (curIdx.toFloat() / maxIdx.toFloat()).coerceIn(0f, 1f),
            modifier = Modifier
                .fillMaxWidth()
                .height(22.dp),
        )

        MochiSlider(
            value = curIdx.toFloat(),
            onValueChange = { v ->
                callbacks.onProStopIndexChanged(drawer, v.roundToInt().coerceIn(0, maxIdx))
            },
            valueRange = 0f..maxIdx.toFloat(),
            steps = (maxIdx - 1).coerceAtLeast(0),
            origin = origin,
            modifier = Modifier.fillMaxWidth(),
        )
    }
}

private data class DialSpec(
    val title: String,
    val valueText: String,
    val maxIdx: Int,
    val curIdx: Int,
    val isLocked: Boolean,
    val origin: Float?,
)

@Composable
private fun HasselbladTickRuler(
    fraction: Float,
    modifier: Modifier = Modifier,
) {
    Canvas(modifier = modifier) {
        val ticks = 29
        val w = size.width
        val h = size.height
        val pad = 8.dp.toPx()
        val usableW = (w - pad * 2f).coerceAtLeast(1f)
        val activeX = pad + usableW * fraction

        // Pointer triangle above active position
        val triW = 4.dp.toPx()
        val triH = 4.5.dp.toPx()
        val path = Path().apply {
            moveTo(activeX, triH)
            lineTo(activeX - triW, 0f)
            lineTo(activeX + triW, 0f)
            close()
        }
        drawPath(path, color = OpenIspPalette.HasselbladOrange)

        val topY = triH + 3.dp.toPx()
        for (i in 0 until ticks) {
            val t = i.toFloat() / (ticks - 1).toFloat()
            val x = pad + usableW * t
            val isMajor = (i % 7 == 0)
            val dist = abs(x - activeX)
            val nearActive = dist < usableW / (ticks * 1.4f)
            val tickH = if (isMajor || nearActive) (h - topY) else (h - topY) * 0.58f
            val color = when {
                nearActive -> OpenIspPalette.HasselbladOrange
                isMajor -> OpenIspPalette.HasselbladOrange.copy(alpha = 0.65f)
                else -> Color.White.copy(alpha = 0.30f)
            }
            drawLine(
                color = color,
                start = Offset(x, h - tickH),
                end = Offset(x, h),
                strokeWidth = if (isMajor || nearActive) 1.6.dp.toPx() else 1.dp.toPx(),
                cap = StrokeCap.Round,
            )
        }
    }
}

private val CAMERA_MODE_LABELS = persistentListOf("拍照", "实况", "视频", "快速视频")
private val CAMERA_MODE_IDS = intArrayOf(0, 3, 2, 1)

@Composable
private fun ModeSwitchRow(
    mode: Int,
    onSelect: (Int) -> Unit,
) {
    val selectedIdx = CAMERA_MODE_IDS.indexOf(mode).coerceAtLeast(0)
    MochiSegmentedControl(
        selectedIndex = selectedIdx,
        onSelect = { idx -> onSelect(CAMERA_MODE_IDS[idx]) },
        items = CAMERA_MODE_LABELS,
        modifier = Modifier.fillMaxWidth(),
    )
}

@Composable
private fun ShutterRow(
    state: CameraUiState,
    callbacks: CameraUiCallbacks,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        // Left: Gallery thumbnail (soft Mochi rounded card, zero harsh border)
        Box(
            modifier = Modifier
                .size(54.dp)
                .clip(RoundedCornerShape(16.dp))
                .background(MochiTheme.colorScheme.surfaceContainer)
                .clickable(onClick = callbacks::onThumbClick),
            contentAlignment = Alignment.Center,
        ) {
            val bmp = state.thumbBitmap
            if (bmp != null && !bmp.isRecycled) {
                Image(
                    bitmap = bmp.asImageBitmap(),
                    contentDescription = "最新照片",
                    contentScale = ContentScale.Crop,
                    modifier = Modifier.fillMaxSize(),
                )
            } else {
                MochiLucideIcon(
                    name = "image",
                    modifier = Modifier.size(22.dp),
                    tint = TextMuted,
                )
            }
        }

        // Center: Hasselblad mechanical shutter button + queue progress ring
        HasselbladShutterButton(
            enabled = state.shutterReady,
            inFlight = state.inFlight,
            maxInFlight = state.maxInFlight,
            isVideoMode = (state.cameraMode == 1 || state.cameraMode == 2),
            isRecording = state.isVideoRecording,
            onClick = callbacks::onShutterClick,
        )

        // Right: Flip Rear/Front camera using genuine mochi-compose dark Tonal icon button
        MochiIconButton(
            onClick = callbacks::onFlipCamera,
            style = MochiButtonStyle.Tonal,
            size = 48.dp,
        ) {
            MochiLucideIcon(
                name = "refresh-cw",
                modifier = Modifier.size(20.dp),
                tint = MochiTheme.colorScheme.onSurface,
            )
        }
    }
}

@Composable
private fun HasselbladShutterButton(
    enabled: Boolean,
    inFlight: Int,
    maxInFlight: Int,
    isVideoMode: Boolean,
    isRecording: Boolean,
    onClick: () -> Unit,
) {
    val interaction = remember { MutableInteractionSource() }
    val pressed by interaction.collectIsPressedAsState()
    val scale by animateFloatAsState(
        targetValue = if (pressed && enabled) 0.90f else 1f,
        animationSpec = spring(dampingRatio = 0.50f, stiffness = Spring.StiffnessMedium),
        label = "shutterScale",
    )
    val queueFrac by animateFloatAsState(
        targetValue = (inFlight.toFloat() / maxInFlight.coerceAtLeast(1).toFloat()).coerceIn(0f, 1f),
        animationSpec = spring(dampingRatio = 0.8f, stiffness = Spring.StiffnessLow),
        label = "queueArc",
    )

    Box(
        modifier = Modifier
            .size(76.dp)
            .scale(scale)
            .clickable(
                enabled = enabled,
                interactionSource = interaction,
                indication = null,
                onClick = onClick,
            ),
        contentAlignment = Alignment.Center,
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            val r = size.minDimension / 2f
            // Outer machined dark bezel
            drawCircle(
                color = Color(0xFF28282E),
                radius = r - 2.dp.toPx(),
                style = Stroke(width = 2.dp.toPx()),
            )
            // Queue processing arc if background shots in flight
            if (queueFrac > 0.01f) {
                val inset = 2.dp.toPx()
                drawArc(
                    color = OpenIspPalette.HasselbladOrange,
                    startAngle = -90f,
                    sweepAngle = 360f * queueFrac,
                    useCenter = false,
                    topLeft = Offset(inset, inset),
                    size = Size(size.width - inset * 2f, size.height - inset * 2f),
                    style = Stroke(width = 2.5.dp.toPx(), cap = StrokeCap.Round),
                )
            }
            // Inner matte anodized shutter cap
            drawCircle(
                color = if (enabled) Color(0xFF222226) else Color(0xFF18181B),
                radius = r - 7.dp.toPx(),
            )
            // Iconic Hasselblad shutter-orange ring (or red record button in VIDEO mode)
            if (isVideoMode) {
                drawCircle(
                    color = Color(0xFFE53935),
                    radius = r - 9.dp.toPx(),
                    style = Stroke(width = 3.2.dp.toPx()),
                )
                if (isRecording) {
                    val sq = 22.dp.toPx()
                    drawRoundRect(
                        color = Color(0xFFE53935),
                        topLeft = Offset(center.x - sq / 2f, center.y - sq / 2f),
                        size = Size(sq, sq),
                        cornerRadius = androidx.compose.ui.geometry.CornerRadius(5.dp.toPx(), 5.dp.toPx()),
                    )
                } else {
                    drawCircle(
                        color = Color(0xFFE53935),
                        radius = r - 15.dp.toPx(),
                    )
                }
            } else {
                drawCircle(
                    color = if (enabled) OpenIspPalette.HasselbladOrange else OpenIspPalette.HasselbladOrange.copy(alpha = 0.35f),
                    radius = r - 9.dp.toPx(),
                    style = Stroke(width = 3.2.dp.toPx()),
                )
            }
        }
    }
}

private fun nearestIntLog(arr: IntArray, target: Int): Int {
    var best = 0
    var diff = Double.MAX_VALUE
    val lt = ln(target.coerceAtLeast(1).toDouble())
    for (i in arr.indices) {
        val d = abs(ln(arr[i].coerceAtLeast(1).toDouble()) - lt)
        if (d < diff) {
            diff = d
            best = i
        }
    }
    return best
}

private fun nearestLongLog(arr: LongArray, target: Long): Int {
    var best = 0
    var diff = Double.MAX_VALUE
    val lt = ln(target.coerceAtLeast(1L).toDouble())
    for (i in arr.indices) {
        val d = abs(ln(arr[i].coerceAtLeast(1L).toDouble()) - lt)
        if (d < diff) {
            diff = d
            best = i
        }
    }
    return best
}
