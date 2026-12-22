package com.sm8650.openisp.ui;

import android.animation.ValueAnimator;
import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.view.View;
import android.view.animation.DecelerateInterpolator;

public final class FocusReticleView extends View {
    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint sunPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final float boxSizePx;
    private final float cornerLenPx;
    private final float strokePx;

    private boolean visible = false;
    private float cx = 0f;
    private float cy = 0f;
    private float scale = 1.0f;
    private float alphaFrac = 1.0f;
    private int color = Color.parseColor("#FFC107");
    private ValueAnimator animator;

    private final Runnable hideRunnable = () -> {
        visible = false;
        invalidate();
    };

    public FocusReticleView(Context context) {
        super(context);
        float d = context.getResources().getDisplayMetrics().density;
        boxSizePx = 68f * d;
        cornerLenPx = 15f * d;
        strokePx = 2.0f * d;

        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(strokePx);
        paint.setStrokeCap(Paint.Cap.SQUARE);

        sunPaint.setStyle(Paint.Style.FILL);
        sunPaint.setStrokeWidth(1.5f * d);
        setWillNotDraw(false);
    }

    public void showAt(float x, float y) {
        removeCallbacks(hideRunnable);
        if (animator != null) animator.cancel();

        cx = x;
        cy = y;
        color = Color.parseColor("#FFC107");
        alphaFrac = 1.0f;
        visible = true;

        animator = ValueAnimator.ofFloat(1.30f, 1.0f);
        animator.setDuration(180);
        animator.setInterpolator(new DecelerateInterpolator());
        animator.addUpdateListener(a -> {
            scale = (float) a.getAnimatedValue();
            invalidate();
        });
        animator.start();
        postDelayed(hideRunnable, 2400);
        invalidate();
    }

    public void onFocusLocked(boolean success) {
        if (!visible) return;
        removeCallbacks(hideRunnable);
        color = success ? Color.parseColor("#69F0AE") : Color.WHITE;
        alphaFrac = 0.95f;
        invalidate();
        postDelayed(hideRunnable, 1400);
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        if (!visible) return;

        int alpha = Math.round(255 * alphaFrac);
        paint.setColor(color);
        paint.setAlpha(alpha);
        sunPaint.setColor(color);
        sunPaint.setAlpha(alpha);

        float half = (boxSizePx * 0.5f) * scale;
        float cLen = cornerLenPx * scale;
        float l = cx - half;
        float r = cx + half;
        float t = cy - half;
        float b = cy + half;

        // Top-left bracket
        canvas.drawLine(l, t, l + cLen, t, paint);
        canvas.drawLine(l, t, l, t + cLen, paint);
        // Top-right bracket
        canvas.drawLine(r - cLen, t, r, t, paint);
        canvas.drawLine(r, t, r, t + cLen, paint);
        // Bottom-left bracket
        canvas.drawLine(l, b - cLen, l, b, paint);
        canvas.drawLine(l, b, l + cLen, b, paint);
        // Bottom-right bracket
        canvas.drawLine(r, b - cLen, r, b, paint);
        canvas.drawLine(r - cLen, b, r, b, paint);

        // Center crosshair dot
        canvas.drawCircle(cx, cy, strokePx * 1.1f, sunPaint);

        // Subtle metering sun glyph on right edge
        float sx = r + strokePx * 4.5f;
        float sy = cy;
        float sr = strokePx * 1.9f;
        sunPaint.setStyle(Paint.Style.STROKE);
        canvas.drawCircle(sx, sy, sr, sunPaint);
        float rayIn = sr + strokePx * 0.8f;
        float rayOut = sr + strokePx * 2.0f;
        for (int i = 0; i < 8; i++) {
            double ang = i * Math.PI / 4.0;
            float dx = (float) Math.cos(ang);
            float dy = (float) Math.sin(ang);
            canvas.drawLine(sx + dx * rayIn, sy + dy * rayIn,
                    sx + dx * rayOut, sy + dy * rayOut, sunPaint);
        }
        sunPaint.setStyle(Paint.Style.FILL);
    }
}
