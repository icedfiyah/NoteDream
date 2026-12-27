package com.notedream.app.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

val NdBackground = Color(0xFF0B0E14)
val NdSurface = Color(0xFF131823)
val NdSurfaceVariant = Color(0xFF1C2333)
val NdPrimary = Color(0xFF4FD1C5)
val NdSecondary = Color(0xFF63B3ED)
val NdTertiary = Color(0xFFF6AD55)
val NdError = Color(0xFFFC8181)
val NdTextPrimary = Color(0xFFE6EDF3)
val NdTextSecondary = Color(0xFF8B949E)
val NdOutline = Color(0xFF2B354B)
val NdOk = Color(0xFF68D391)

private val DarkColors = darkColorScheme(
    primary = NdPrimary,
    onPrimary = Color(0xFF062022),
    primaryContainer = Color(0xFF134E4A),
    onPrimaryContainer = Color(0xFFB2F5EA),
    secondary = NdSecondary,
    onSecondary = Color(0xFF082032),
    secondaryContainer = Color(0xFF1A365D),
    onSecondaryContainer = Color(0xFFBEE3F8),
    tertiary = NdTertiary,
    onTertiary = Color(0xFF2D1B06),
    background = NdBackground,
    onBackground = NdTextPrimary,
    surface = NdSurface,
    onSurface = NdTextPrimary,
    surfaceVariant = NdSurfaceVariant,
    onSurfaceVariant = NdTextSecondary,
    outline = NdOutline,
    error = NdError,
    onError = Color(0xFF2E0B0B),
)

private val TechnicalTypography = Typography(
    headlineSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 20.sp,
        lineHeight = 26.sp,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 15.sp,
        lineHeight = 20.sp,
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 13.sp,
        lineHeight = 18.sp,
    ),
    bodySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 11.sp,
        lineHeight = 16.sp,
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Medium,
        fontSize = 11.sp,
        lineHeight = 14.sp,
    ),
)

@Composable
fun NoteDreamTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = DarkColors,
        typography = TechnicalTypography,
        content = content,
    )
}
