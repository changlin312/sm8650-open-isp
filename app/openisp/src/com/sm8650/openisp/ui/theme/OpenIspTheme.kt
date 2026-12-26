package com.sm8650.openisp.ui.theme

import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import ui.feice.mochi.theme.MochiColorScheme
import ui.feice.mochi.theme.MochiMaterials
import ui.feice.mochi.theme.MochiScrollEdge
import ui.feice.mochi.theme.MochiTheme
import ui.feice.mochi.theme.MochiTopBarStyle
import ui.feice.mochi.theme.PaletteStyle
import ui.feice.mochi.theme.darkColorScheme
import ui.feice.mochi.theme.lightColorScheme

object OpenIspPalette {
    val HasselbladOrange = Color(0xFFF26E22)
    val LightCanvas = Color(0xFFF5F5F7)
    val LightCard = Color(0xFFFFFFFF)
    val LightMutedSurface = Color(0xFFEEEEF0)
    val LightInk = Color(0xFF141416)
    val LightSubtleInk = Color(0xFF6B6E75)
    val LightDivider = Color(0xFFE4E4E8)

    val DarkCanvas = Color(0xFF0B0B0D)
    val DarkCard = Color(0xFF161619)
    val DarkMutedSurface = Color(0xFF222226)
    val DarkInk = Color(0xFFF5F5F7)
    val DarkSubtleInk = Color(0xFF9A9CA3)
}

val OpenIspNoGlassMaterials = MochiMaterials(
    bar = null,
    scrollEdge = MochiScrollEdge(style = MochiTopBarStyle.SolidFade),
    control = null,
    menu = null,
    alert = null,
    sheet = null,
)

fun openIspLightColorScheme(): MochiColorScheme = lightColorScheme(
    keyColor = OpenIspPalette.HasselbladOrange,
    style = PaletteStyle.Fidelity,
).copy(
    primary = OpenIspPalette.HasselbladOrange,
    onPrimary = Color.White,
    primaryContainer = Color(0xFFFFE5D6),
    onPrimaryContainer = Color(0xFF4A1A00),
    background = OpenIspPalette.LightCanvas,
    surface = OpenIspPalette.LightCanvas,
    surfaceContainerLowest = OpenIspPalette.LightCard,
    surfaceContainerLow = OpenIspPalette.LightCard,
    surfaceContainer = OpenIspPalette.LightMutedSurface,
    surfaceContainerHigh = Color(0xFFE6E6EA),
    onBackground = OpenIspPalette.LightInk,
    onSurface = OpenIspPalette.LightInk,
    onSurfaceVariant = OpenIspPalette.LightSubtleInk,
    outlineVariant = OpenIspPalette.LightDivider,
)

fun openIspDarkColorScheme(): MochiColorScheme = darkColorScheme(
    keyColor = OpenIspPalette.HasselbladOrange,
    style = PaletteStyle.Fidelity,
).withPureBlackDark(true).copy(
    primary = OpenIspPalette.HasselbladOrange,
    onPrimary = Color.White,
    background = OpenIspPalette.DarkCanvas,
    surface = OpenIspPalette.DarkCanvas,
    surfaceContainerLowest = OpenIspPalette.DarkCanvas,
    surfaceContainerLow = OpenIspPalette.DarkCard,
    surfaceContainer = OpenIspPalette.DarkMutedSurface,
    onBackground = OpenIspPalette.DarkInk,
    onSurface = OpenIspPalette.DarkInk,
    onSurfaceVariant = OpenIspPalette.DarkSubtleInk,
)

@Composable
fun OpenIspTheme(
    darkTheme: Boolean = false,
    content: @Composable () -> Unit,
) {
    val colors = if (darkTheme) openIspDarkColorScheme() else openIspLightColorScheme()
    MochiTheme(
        colors = colors,
        materials = OpenIspNoGlassMaterials,
        content = content,
    )
}
