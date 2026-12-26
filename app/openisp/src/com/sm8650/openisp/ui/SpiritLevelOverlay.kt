package com.sm8650.openisp.ui

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.view.HapticFeedbackConstants
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.sm8650.openisp.ui.theme.OpenIspPalette
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.sqrt

// Tight optical-grade level thresholds with small hysteresis to avoid boundary chatter
private const val ROLL_SNAP_IN_DEG = 0.45f
private const val ROLL_SNAP_OUT_DEG = 0.75f
private const val PITCH_SNAP_IN_DEG = 0.70f
private const val PITCH_SNAP_OUT_DEG = 1.10f
private const val FLAT_SNAP_IN_DEG = 0.60f
private const val FLAT_SNAP_OUT_DEG = 1.00f

private const val ROLL_VISIBLE_MAX_DEG = 18.0f
private const val PITCH_VISIBLE_MAX_DEG = 22.0f
private const val FLAT_ENTER_Z_RATIO = 0.91f   // ~24.5 deg from straight down/up
private const val FLAT_EXIT_Z_RATIO = 0.87f    // ~29.5 deg hysteresis

@Composable
fun SpiritLevelOverlay(
    enabled: Boolean,
    modifier: Modifier = Modifier,
) {
    if (!enabled) return

    val context = LocalContext.current
    val view = LocalView.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var rollDeg by remember { mutableFloatStateOf(0f) }
    var pitchDeg by remember { mutableFloatStateOf(0f) }
    var flatMode by remember { mutableStateOf(false) }
    var flatXDeg by remember { mutableFloatStateOf(0f) }
    var flatYDeg by remember { mutableFloatStateOf(0f) }
    var isRollLevel by remember { mutableStateOf(false) }
    var isBothLevel by remember { mutableStateOf(false) }
    var isVisible by remember { mutableStateOf(false) }
    var cardinalDeg by remember { mutableFloatStateOf(0f) }

    DisposableEffect(context, lifecycleOwner, enabled) {
        val sm = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
        val sensor = sm?.getDefaultSensor(Sensor.TYPE_GRAVITY)
            ?: sm?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)

        var fx = 0f
        var fy = 0f
        var fz = 0f
        var initialized = false
        var wasRollLevel = false
        var wasPitchLevel = false
        var wasBothLevel = false
        var inFlat = false

        val listener = object : SensorEventListener {
            override fun onSensorChanged(event: SensorEvent) {
                val alpha = 0.18f
                if (!initialized) {
                    fx = event.values[0]
                    fy = event.values[1]
                    fz = event.values[2]
                    initialized = true
                } else {
                    fx += alpha * (event.values[0] - fx)
                    fy += alpha * (event.values[1] - fy)
                    fz += alpha * (event.values[2] - fz)
                }

                val norm = sqrt(fx * fx + fy * fy + fz * fz)
                if (norm < 1.0f) return
                val nx = fx / norm
                val ny = fy / norm
                val nz = fz / norm
                val absZ = abs(nz)

                inFlat = if (inFlat) absZ > FLAT_EXIT_Z_RATIO else absZ > FLAT_ENTER_Z_RATIO
                flatMode = inFlat

                if (inFlat) {
                    val signZ = if (nz >= 0f) 1f else -1f
                    // Tilt offsets from vertical in degrees
                    val dx = (atan2(nx.toDouble(), absZ.toDouble()) * 180.0 / PI).toFloat() * signZ
                    val dy = (atan2(ny.toDouble(), absZ.toDouble()) * 180.0 / PI).toFloat() * signZ
                    val totalTilt = sqrt(dx * dx + dy * dy)
                    flatXDeg = dx
                    flatYDeg = dy
                    isVisible = totalTilt <= 22f

                    val nowFlatLevel = if (wasBothLevel) {
                        totalTilt <= FLAT_SNAP_OUT_DEG
                    } else {
                        totalTilt <= FLAT_SNAP_IN_DEG
                    }
                    if (nowFlatLevel && !wasBothLevel && isVisible) {
                        view.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
                    }
                    wasRollLevel = nowFlatLevel
                    wasPitchLevel = nowFlatLevel
                    wasBothLevel = nowFlatLevel
                    isRollLevel = nowFlatLevel
                    isBothLevel = nowFlatLevel
                } else {
                    // Angle of gravity projected onto screen XY plane (0 = upright portrait)
                    val screenAngleDeg = (atan2(nx.toDouble(), ny.toDouble()) * 180.0 / PI).toFloat()
                    // Snap reference to nearest 90-degree cardinal orientation (portrait / landscape)
                    val nearestCardinal = (Math.round(screenAngleDeg / 90f) * 90f)
                    var relRoll = screenAngleDeg - nearestCardinal
                    while (relRoll > 180f) relRoll -= 360f
                    while (relRoll < -180f) relRoll += 360f

                    // Pitch: angle away from perpendicular-to-ground (0 = vertical phone)
                    val xyMag = sqrt(nx * nx + ny * ny)
                    val relPitch = (atan2(nz.toDouble(), xyMag.toDouble()) * 180.0 / PI).toFloat()

                    cardinalDeg = nearestCardinal
                    rollDeg = relRoll
                    pitchDeg = relPitch
                    isVisible = abs(relRoll) <= ROLL_VISIBLE_MAX_DEG && abs(relPitch) <= PITCH_VISIBLE_MAX_DEG

                    val nowRoll = if (wasRollLevel) {
                        abs(relRoll) <= ROLL_SNAP_OUT_DEG
                    } else {
                        abs(relRoll) <= ROLL_SNAP_IN_DEG
                    }
                    val nowPitch = if (wasPitchLevel) {
                        abs(relPitch) <= PITCH_SNAP_OUT_DEG
                    } else {
                        abs(relPitch) <= PITCH_SNAP_IN_DEG
                    }
                    val nowBoth = nowRoll && nowPitch

                    if (isVisible) {
                        if (nowBoth && !wasBothLevel) {
                            // Stage 2: Full dual-axis (Roll + Pitch) lock — firmer confirmation tick
                            view.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
                        } else if (nowRoll && !wasRollLevel) {
                            // Stage 1: Horizontal Roll-only lock — subtle light tick
                            view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                        }
                    }

                    wasRollLevel = nowRoll
                    wasPitchLevel = nowPitch
                    wasBothLevel = nowBoth
                    isRollLevel = nowRoll
                    isBothLevel = nowBoth
                }
            }

            override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
        }

        fun register() {
            if (sm != null && sensor != null) {
                sm.registerListener(listener, sensor, SensorManager.SENSOR_DELAY_UI)
            }
        }

        fun unregister() {
            sm?.unregisterListener(listener)
        }

        val observer = LifecycleEventObserver { _, ev ->
            when (ev) {
                Lifecycle.Event.ON_RESUME -> register()
                Lifecycle.Event.ON_PAUSE -> unregister()
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        if (lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
            register()
        }

        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            unregister()
        }
    }

    val overlayAlpha by animateFloatAsState(
        targetValue = if (isVisible) 1f else 0f,
        animationSpec = tween(durationMillis = 180),
        label = "levelAlpha",
    )
    if (overlayAlpha <= 0.01f) return

    Canvas(modifier = modifier) {
        val cx = size.width / 2f
        val cy = size.height / 2f
        val accent = OpenIspPalette.HasselbladOrange.copy(alpha = 0.96f * overlayAlpha)
        val stage1Amber = Color(0xFFFFB074).copy(alpha = 0.92f * overlayAlpha)
        val baseWhite = Color.White.copy(alpha = 0.42f * overlayAlpha)
        val brightWhite = Color.White.copy(alpha = 0.82f * overlayAlpha)
        val shadow = Color.Black.copy(alpha = 0.35f * overlayAlpha)

        if (flatMode) {
            // Top-down / flat-lay dual crosshair mode (GCam-inspired)
            val arm = 14.dp.toPx()
            val stroke = 1.4.dp.toPx()
            val maxShift = 42.dp.toPx()
            val dx = if (isBothLevel) 0f else (flatXDeg / 15f).coerceIn(-1f, 1f) * maxShift
            val dy = if (isBothLevel) 0f else (flatYDeg / 15f).coerceIn(-1f, 1f) * maxShift

            // Fixed center reference crosshair
            drawLine(shadow, Offset(cx - arm, cy), Offset(cx + arm, cy), stroke + 1.2.dp.toPx(), StrokeCap.Round)
            drawLine(shadow, Offset(cx, cy - arm), Offset(cx, cy + arm), stroke + 1.2.dp.toPx(), StrokeCap.Round)
            drawLine(baseWhite, Offset(cx - arm, cy), Offset(cx + arm, cy), stroke, StrokeCap.Round)
            drawLine(baseWhite, Offset(cx, cy - arm), Offset(cx, cy + arm), stroke, StrokeCap.Round)

            // Floating tilt crosshair
            val fx = cx + dx
            val fy = cy + dy
            val fg = if (isBothLevel) accent else brightWhite
            val fArm = arm * 0.86f
            drawLine(shadow, Offset(fx - fArm, fy), Offset(fx + fArm, fy), stroke + 1.2.dp.toPx(), StrokeCap.Round)
            drawLine(shadow, Offset(fx, fy - fArm), Offset(fx, fy + fArm), stroke + 1.2.dp.toPx(), StrokeCap.Round)
            drawLine(fg, Offset(fx - fArm, fy), Offset(fx + fArm, fy), stroke, StrokeCap.Round)
            drawLine(fg, Offset(fx, fy - fArm), Offset(fx, fy + fArm), stroke, StrokeCap.Round)
        } else {
            // Two-stage dual-axis horizontal (Roll) + vertical tilt (Pitch) mode:
            // Stage 1 (Roll only): Roll bar snaps to 0 deg + soft warm amber + light CLOCK_TICK haptic
            // Stage 2 (Roll + Pitch): Entire horizon + center anchor dot snaps to vivid Hasselblad orange + CONFIRM haptic
            val refGap = 36.dp.toPx()
            val refLen = 14.dp.toPx()
            val innerHalf = 30.dp.toPx()
            val pitchHalf = 10.dp.toPx()
            val maxPitchPx = 28.dp.toPx()
            val stroke = 1.4.dp.toPx()

            rotate(degrees = -cardinalDeg, pivot = Offset(cx, cy)) {
                val refColor = when {
                    isBothLevel -> accent
                    isRollLevel -> stage1Amber
                    else -> baseWhite
                }
                val rollColor = when {
                    isBothLevel -> accent
                    isRollLevel -> stage1Amber
                    else -> brightWhite
                }

                // Fixed outer horizon reference ticks (left & right)
                drawLine(shadow, Offset(cx - refGap - refLen, cy), Offset(cx - refGap, cy), stroke + 1.2.dp.toPx(), StrokeCap.Round)
                drawLine(shadow, Offset(cx + refGap, cy), Offset(cx + refGap + refLen, cy), stroke + 1.2.dp.toPx(), StrokeCap.Round)
                drawLine(refColor, Offset(cx - refGap - refLen, cy), Offset(cx - refGap, cy), stroke, StrokeCap.Round)
                drawLine(refColor, Offset(cx + refGap, cy), Offset(cx + refGap + refLen, cy), stroke, StrokeCap.Round)

                // Stage 1 & 2 Roll bar (snaps cleanly to 0 deg as soon as Roll is level)
                val drawRoll = if (isRollLevel) 0f else rollDeg
                rotate(degrees = drawRoll, pivot = Offset(cx, cy)) {
                    drawLine(shadow, Offset(cx - innerHalf, cy), Offset(cx + innerHalf, cy), stroke + 1.2.dp.toPx(), StrokeCap.Round)
                    drawLine(rollColor, Offset(cx - innerHalf, cy), Offset(cx + innerHalf, cy), stroke, StrokeCap.Round)
                }

                // Dynamic Pitch bar (shifts vertically with forward/backward tilt; merges into orange anchor dot at Stage 2)
                if (!isBothLevel) {
                    val drawPitchPx = (pitchDeg / 18f).coerceIn(-1f, 1f) * maxPitchPx
                    val py = cy + drawPitchPx
                    drawLine(shadow, Offset(cx - pitchHalf, py), Offset(cx + pitchHalf, py), stroke + 1.2.dp.toPx(), StrokeCap.Round)
                    drawLine(brightWhite, Offset(cx - pitchHalf, py), Offset(cx + pitchHalf, py), stroke, StrokeCap.Round)
                } else {
                    drawCircle(color = accent, radius = 2.8.dp.toPx(), center = Offset(cx, cy))
                }
            }
        }
    }
}
