package com.sm8650.openisp.ui;

import android.app.Activity;
import android.app.AlertDialog;
import android.graphics.Color;
import android.graphics.Insets;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.Toast;

import com.sm8650.openisp.settings.OpenIspSettings;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public class SettingsActivity extends Activity {
    private static final int JPEG_Q_MIN = 85;
    private static final int JPEG_Q_MAX = 100;
    private static final int[] JPEG_PRESETS = {88, 92, 95, 98, 100};
    private static final float[] WB_STRENGTH_PRESETS = {0.25f, 0.50f, 0.75f, 1.00f};
    private static final String[] WB_STRENGTH_LABELS = {"0.25 轻", "0.50 推荐", "0.75 浓", "1.00 强"};
    private static final float[] HDR_VALUES = {0.0f, 1.8f, 2.3f, 2.8f};
    private static final String[] HDR_LABELS = {"关闭(SDR)", "1.8 EV", "2.3 EV", "2.8 EV"};
    private static final int[] FRAME_VALUES = {0, 4, 6, 8};
    private static final String[] FRAME_LABELS = {"自动", "4 帧", "6 帧", "8 帧"};

    private TextView jpegValueText;
    private SeekBar jpegSeek;
    private final List<Button> jpegPresetBtns = new ArrayList<>();
    private Switch dngSwitch;
    private Switch mfsrSwitch;
    private final List<Button> hdrBtns = new ArrayList<>();
    private final List<Button> wbBtns = new ArrayList<>();
    private LinearLayout wbStrengthBlock;
    private TextView wbStrengthValueText;
    private SeekBar wbStrengthSeek;
    private final List<Button> wbStrengthPresetBtns = new ArrayList<>();
    private final List<Button> expPolicyBtns = new ArrayList<>();
    private final List<Button> frameBtns = new ArrayList<>();
    private final List<Button> alphaBtns = new ArrayList<>();

    private boolean suppressCallbacks = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        buildUi();
        syncUiFromPrefs();
    }

    private int dp(float v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private GradientDrawable roundBg(int fill, int stroke, float radiusDp) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fill);
        d.setCornerRadius(dp(radiusDp));
        if (stroke != 0) d.setStroke(dp(1f), stroke);
        return d;
    }

    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#0B0B0C"));
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            Insets bars = insets.getInsets(WindowInsets.Type.systemBars());
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
            return insets;
        });

        // --- Top App Bar ---
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setBackgroundColor(Color.parseColor("#121316"));
        topBar.setPadding(dp(10), dp(10), dp(14), dp(10));

        Button backBtn = new Button(this);
        backBtn.setText("← 返回");
        backBtn.setAllCaps(false);
        backBtn.setTextSize(13f);
        backBtn.setTextColor(Color.parseColor("#ECEFF1"));
        backBtn.setBackground(roundBg(Color.parseColor("#1E2025"), Color.parseColor("#37474F"), 8));
        backBtn.setPadding(dp(12), 0, dp(12), 0);
        backBtn.setMinimumWidth(0);
        backBtn.setMinWidth(0);
        backBtn.setOnClickListener(v -> finish());
        topBar.addView(backBtn, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(34)));

        TextView title = new TextView(this);
        title.setText("相机与显影设置");
        title.setTextColor(Color.WHITE);
        title.setTextSize(17f);
        title.setTypeface(null, Typeface.BOLD);
        title.setPadding(dp(14), 0, 0, 0);
        topBar.addView(title, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        root.addView(topBar, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // --- Scrollable Settings Content ---
        ScrollView scroll = new ScrollView(this);
        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        content.setPadding(dp(14), dp(12), dp(14), dp(28));

        // ================= Section 1: 画质与输出 =================
        addSectionHeader(content, "画质与输出");
        LinearLayout outCard = addCard(content);

        // 1a. JPEG Quality slider + quick presets
        LinearLayout jpegHeader = new LinearLayout(this);
        jpegHeader.setOrientation(LinearLayout.HORIZONTAL);
        jpegHeader.setGravity(Gravity.CENTER_VERTICAL);
        TextView jpegTitle = makeItemTitle("JPEG 压缩质量");
        jpegHeader.addView(jpegTitle, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        jpegValueText = new TextView(this);
        jpegValueText.setTextColor(Color.parseColor("#FFCA28"));
        jpegValueText.setTextSize(14f);
        jpegValueText.setTypeface(null, Typeface.BOLD);
        jpegHeader.addView(jpegValueText);
        outCard.addView(jpegHeader);

        outCard.addView(makeItemDesc("默认 Q92 为视觉无损甜点档（体积省 ~27%）；Q98/100 接近极限保留，体积明显增大。"));

        jpegSeek = new SeekBar(this);
        jpegSeek.setMax(JPEG_Q_MAX - JPEG_Q_MIN);
        jpegSeek.setPadding(dp(4), dp(8), dp(4), dp(8));
        jpegSeek.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                if (suppressCallbacks) return;
                int q = JPEG_Q_MIN + progress;
                OpenIspSettings.setJpegQuality(SettingsActivity.this, q);
                refreshJpegUi(q);
            }
            @Override public void onStartTrackingTouch(SeekBar seekBar) {}
            @Override public void onStopTrackingTouch(SeekBar seekBar) {}
        });
        outCard.addView(jpegSeek, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        LinearLayout presetRow = new LinearLayout(this);
        presetRow.setOrientation(LinearLayout.HORIZONTAL);
        presetRow.setPadding(0, dp(2), 0, dp(4));
        for (int q : JPEG_PRESETS) {
            final int qVal = q;
            Button b = makeSegBtn(q == 92 ? "92 推荐" : String.valueOf(q), v -> {
                OpenIspSettings.setJpegQuality(this, qVal);
                suppressCallbacks = true;
                jpegSeek.setProgress(Math.max(0, qVal - JPEG_Q_MIN));
                suppressCallbacks = false;
                refreshJpegUi(qVal);
            });
            jpegPresetBtns.add(b);
            presetRow.addView(b, segLp(1f));
        }
        outCard.addView(presetRow);

        addDivider(outCard);

        // 1b. Save 16-bit DNG
        dngSwitch = addSwitchRow(outCard, "同时保存 16-bit 线性 DNG（RAW）",
                "无损保留多帧融合 + NPU 降噪后的 16-bit Bayer 底片（每张约 24 MB）。",
                checked -> OpenIspSettings.setSaveDng(this, checked));

        addDivider(outCard);

        // 1c. 27MP 1.5x MFSR
        mfsrSwitch = addSwitchRow(outCard, "主摄 1.5× 手持超分（27MP MFSR）",
                "1.0×–1.99× 自动启用 6000×4500 纯物理亚像素重建，切至 2.0× ISZ/超广自动回退 12M。",
                checked -> OpenIspSettings.setMfsr15x(this, checked));

        addDivider(outCard);

        // 1d. Ultra HDR Headroom
        outCard.addView(makeItemTitle("Ultra HDR 高光余量（ISO 21496-1 Gain Map）"));
        outCard.addView(makeItemDesc("仅扩展高光动态范围，不虚假提亮中灰；设为关闭则输出纯 Display P3 SDR。"));
        addSegmentRow(outCard, HDR_LABELS, hdrBtns, idx -> {
            OpenIspSettings.setHdrHeadroom(this, HDR_VALUES[idx]);
            refreshSegmented(hdrBtns, idx);
        });

        // ================= Section 2: 曝光与色彩 =================
        addSectionHeader(content, "曝光与色彩");
        LinearLayout colorCard = addCard(content);

        // 2a. WB mode
        colorCard.addView(makeItemTitle("白平衡策略"));
        colorCard.addView(makeItemDesc("自然：模拟人眼不完全色适应（tanh 软饱和 + 去黄绿暖琥珀轴）；还原：100% 原厂 AWB。"));
        addSegmentRow(colorCard, new String[]{"自然（推荐）", "还原（原厂 AWB）"}, wbBtns, idx -> {
            OpenIspSettings.setWbMode(this, idx);
            refreshSegmented(wbBtns, idx);
            refreshWbStrengthEnabled(idx == 0);
        });

        // 2a-2. Natural WB strength slider (0.00..1.00, step 0.05, default 0.50)
        wbStrengthBlock = new LinearLayout(this);
        wbStrengthBlock.setOrientation(LinearLayout.VERTICAL);
        wbStrengthBlock.setPadding(0, dp(10), 0, 0);

        LinearLayout wbStrHeader = new LinearLayout(this);
        wbStrHeader.setOrientation(LinearLayout.HORIZONTAL);
        wbStrHeader.setGravity(Gravity.CENTER_VERTICAL);
        TextView wbStrTitle = makeItemTitle("自然白平衡氛围系数");
        wbStrHeader.addView(wbStrTitle, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        wbStrengthValueText = new TextView(this);
        wbStrengthValueText.setTextColor(Color.parseColor("#FFCA28"));
        wbStrengthValueText.setTextSize(14f);
        wbStrengthValueText.setTypeface(null, Typeface.BOLD);
        wbStrHeader.addView(wbStrengthValueText);
        wbStrengthBlock.addView(wbStrHeader);

        wbStrengthBlock.addView(makeItemDesc("步进 0.05：0.00 等同原厂还原，0.50 为当前推荐默认值，越大保留越多环境暖/冷氛围。"));

        wbStrengthSeek = new SeekBar(this);
        wbStrengthSeek.setMax(20); // 0..20 -> 0.00..1.00 step 0.05
        wbStrengthSeek.setPadding(dp(4), dp(8), dp(4), dp(8));
        wbStrengthSeek.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                if (suppressCallbacks) return;
                float val = progress * 0.05f;
                OpenIspSettings.setWbStrength(SettingsActivity.this, val);
                refreshWbStrengthUi(val);
            }
            @Override public void onStartTrackingTouch(SeekBar seekBar) {}
            @Override public void onStopTrackingTouch(SeekBar seekBar) {}
        });
        wbStrengthBlock.addView(wbStrengthSeek, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        LinearLayout wbPresetRow = new LinearLayout(this);
        wbPresetRow.setOrientation(LinearLayout.HORIZONTAL);
        wbPresetRow.setPadding(0, dp(2), 0, dp(2));
        for (int i = 0; i < WB_STRENGTH_PRESETS.length; i++) {
            final float pVal = WB_STRENGTH_PRESETS[i];
            Button b = makeSegBtn(WB_STRENGTH_LABELS[i], v -> {
                OpenIspSettings.setWbStrength(this, pVal);
                suppressCallbacks = true;
                wbStrengthSeek.setProgress(Math.round(pVal / 0.05f));
                suppressCallbacks = false;
                refreshWbStrengthUi(pVal);
            });
            wbStrengthPresetBtns.add(b);
            wbPresetRow.addView(b, segLp(1f));
        }
        wbStrengthBlock.addView(wbPresetRow);
        colorCard.addView(wbStrengthBlock);

        addDivider(colorCard);

        // 2b. Exposure policy
        colorCard.addView(makeItemTitle("测光与显影反差策略"));
        colorCard.addView(makeItemDesc("全局 ROI：仅作单一全局增益、关闭局部暗部提亮、克制饱和度；旧基线用于 A/B 对照。"));
        addSegmentRow(colorCard, new String[]{"全局 ROI（自然）", "旧基线（含局部提亮）"}, expPolicyBtns, idx -> {
            OpenIspSettings.setExpPolicy(this, idx);
            refreshSegmented(expPolicyBtns, idx);
        });

        // ================= Section 3: 多帧合成与降噪 =================
        addSectionHeader(content, "多帧合成与 NPU 降噪");
        LinearLayout burstCard = addCard(content);

        // 3a. Burst frame count
        burstCard.addView(makeItemTitle("连拍帧数"));
        burstCard.addView(makeItemDesc("自动模式按 ISO 动态选择 4/6/8 帧（超广角极暗光自动增至 10–12 帧）。"));
        addSegmentRow(burstCard, FRAME_LABELS, frameBtns, idx -> {
            OpenIspSettings.setBurstFrames(this, FRAME_VALUES[idx]);
            refreshSegmented(frameBtns, idx);
        });

        addDivider(burstCard);

        // 3b. NPU residual blend alpha
        burstCard.addView(makeItemTitle("NPU 降噪残差混合（α）"));
        burstCard.addView(makeItemDesc("自适应按 ELD 信噪比与运动度混合，保留真实微纹理防止“塑料感”；全 AI 强制 α=1.0。"));
        addSegmentRow(burstCard, new String[]{"自适应保真（推荐）", "全 AI（α=1.0）"}, alphaBtns, idx -> {
            OpenIspSettings.setFullAiAlpha(this, idx == 1);
            refreshSegmented(alphaBtns, idx);
        });

        // ================= Reset to Defaults Button =================
        Button resetBtn = new Button(this);
        resetBtn.setText("恢复全部默认设置");
        resetBtn.setAllCaps(false);
        resetBtn.setTextSize(14f);
        resetBtn.setTypeface(null, Typeface.BOLD);
        resetBtn.setTextColor(Color.parseColor("#FFCDD2"));
        resetBtn.setBackground(roundBg(Color.parseColor("#3B1518"), Color.parseColor("#E57373"), 10));
        resetBtn.setOnClickListener(v -> confirmReset());
        LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(46));
        rlp.topMargin = dp(20);
        content.addView(resetBtn, rlp);

        scroll.addView(content);
        root.addView(scroll, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
        setContentView(root);
    }

    private void confirmReset() {
        new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("恢复默认设置")
                .setMessage("将 JPEG 质量（Q92）、HDR 余量（2.3 EV）、白平衡（自然）、全局 ROI 测光、连拍帧数（自动）及 27M 超分等全部参数重置为出厂推荐值？")
                .setPositiveButton("恢复默认", (d, w) -> {
                    OpenIspSettings.resetAllToDefaults(this);
                    syncUiFromPrefs();
                    Toast.makeText(this, "已恢复全部默认设置", Toast.LENGTH_SHORT).show();
                })
                .setNegativeButton("取消", null)
                .show();
    }

    private void syncUiFromPrefs() {
        suppressCallbacks = true;
        int q = OpenIspSettings.getJpegQuality(this);
        jpegSeek.setProgress(Math.max(0, Math.min(JPEG_Q_MAX - JPEG_Q_MIN, q - JPEG_Q_MIN)));
        refreshJpegUi(q);

        dngSwitch.setChecked(OpenIspSettings.getSaveDng(this));
        mfsrSwitch.setChecked(OpenIspSettings.getMfsr15x(this));

        float hdr = OpenIspSettings.getHdrHeadroom(this);
        int hdrIdx = 2;
        for (int i = 0; i < HDR_VALUES.length; i++) {
            if (Math.abs(HDR_VALUES[i] - hdr) < 0.1f) {
                hdrIdx = i;
                break;
            }
        }
        refreshSegmented(hdrBtns, hdrIdx);
        int wbModeVal = OpenIspSettings.getWbMode(this);
        refreshSegmented(wbBtns, wbModeVal);
        float wbStr = OpenIspSettings.getWbStrength(this);
        wbStrengthSeek.setProgress(Math.max(0, Math.min(20, Math.round(wbStr / 0.05f))));
        refreshWbStrengthUi(wbStr);
        refreshWbStrengthEnabled(wbModeVal == 0);
        refreshSegmented(expPolicyBtns, OpenIspSettings.getExpPolicy(this));

        int frames = OpenIspSettings.getBurstFrames(this);
        int fIdx = 0;
        for (int i = 0; i < FRAME_VALUES.length; i++) {
            if (FRAME_VALUES[i] == frames) {
                fIdx = i;
                break;
            }
        }
        refreshSegmented(frameBtns, fIdx);
        refreshSegmented(alphaBtns, OpenIspSettings.getFullAiAlpha(this) ? 1 : 0);
        suppressCallbacks = false;
    }

    private void refreshWbStrengthUi(float val) {
        String tag = (Math.abs(val - 0.50f) < 0.01f) ? "（推荐）"
                : (val < 0.01f ? "（同还原）" : "");
        wbStrengthValueText.setText(String.format(Locale.US, "%.2f %s", val, tag).trim());
        int sel = -1;
        for (int i = 0; i < WB_STRENGTH_PRESETS.length; i++) {
            if (Math.abs(WB_STRENGTH_PRESETS[i] - val) < 0.01f) sel = i;
        }
        refreshSegmented(wbStrengthPresetBtns, sel);
    }

    private void refreshWbStrengthEnabled(boolean enabled) {
        if (wbStrengthBlock != null) {
            wbStrengthBlock.setAlpha(enabled ? 1.0f : 0.42f);
        }
        if (wbStrengthSeek != null) wbStrengthSeek.setEnabled(enabled);
        for (Button b : wbStrengthPresetBtns) b.setEnabled(enabled);
    }

    private void refreshJpegUi(int q) {
        String tag = (q == 92) ? "（推荐）" : (q == 100 ? "（极限）" : "");
        jpegValueText.setText(String.format(Locale.US, "Q%d %s", q, tag).trim());
        int sel = -1;
        for (int i = 0; i < JPEG_PRESETS.length; i++) {
            if (JPEG_PRESETS[i] == q) sel = i;
        }
        refreshSegmented(jpegPresetBtns, sel);
    }

    private void addSectionHeader(LinearLayout parent, String text) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(Color.parseColor("#90A4AE"));
        tv.setTextSize(12.5f);
        tv.setTypeface(null, Typeface.BOLD);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(14);
        lp.bottomMargin = dp(6);
        lp.leftMargin = dp(4);
        parent.addView(tv, lp);
    }

    private LinearLayout addCard(LinearLayout parent) {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(roundBg(Color.parseColor("#16181D"), Color.parseColor("#262B34"), 12));
        card.setPadding(dp(14), dp(12), dp(14), dp(12));
        parent.addView(card, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        return card;
    }

    private void addDivider(LinearLayout card) {
        View div = new View(this);
        div.setBackgroundColor(Color.parseColor("#252932"));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1));
        lp.topMargin = dp(12);
        lp.bottomMargin = dp(12);
        card.addView(div, lp);
    }

    private TextView makeItemTitle(String text) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(Color.parseColor("#F5F7FA"));
        tv.setTextSize(14.5f);
        tv.setTypeface(null, Typeface.BOLD);
        return tv;
    }

    private TextView makeItemDesc(String text) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(Color.parseColor("#8A96A3"));
        tv.setTextSize(11.5f);
        tv.setPadding(0, dp(3), 0, dp(6));
        return tv;
    }

    private interface BoolConsumer {
        void accept(boolean v);
    }

    private interface IntConsumer {
        void accept(int v);
    }

    private Switch addSwitchRow(LinearLayout card, String title, String desc, BoolConsumer onChanged) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);

        LinearLayout texts = new LinearLayout(this);
        texts.setOrientation(LinearLayout.VERTICAL);
        texts.addView(makeItemTitle(title));
        TextView d = makeItemDesc(desc);
        d.setPadding(0, dp(2), dp(10), 0);
        texts.addView(d);

        Switch sw = new Switch(this);
        sw.setOnCheckedChangeListener((btn, isChecked) -> {
            if (!suppressCallbacks) onChanged.accept(isChecked);
        });

        row.addView(texts, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        row.addView(sw, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        card.addView(row);
        return sw;
    }

    private void addSegmentRow(LinearLayout card, String[] labels, List<Button> outBtns, IntConsumer onSelect) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setPadding(0, dp(2), 0, dp(2));
        for (int i = 0; i < labels.length; i++) {
            final int idx = i;
            Button b = makeSegBtn(labels[i], v -> onSelect.accept(idx));
            outBtns.add(b);
            row.addView(b, segLp(1f));
        }
        card.addView(row);
    }

    private Button makeSegBtn(String text, View.OnClickListener listener) {
        Button b = new Button(this);
        b.setText(text);
        b.setAllCaps(false);
        b.setTextSize(12f);
        b.setPadding(dp(4), 0, dp(4), 0);
        b.setMinimumWidth(0);
        b.setMinWidth(0);
        b.setOnClickListener(listener);
        return b;
    }

    private LinearLayout.LayoutParams segLp(float weight) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, dp(36), weight);
        lp.setMargins(dp(3), 0, dp(3), 0);
        return lp;
    }

    private void refreshSegmented(List<Button> btns, int selectedIdx) {
        for (int i = 0; i < btns.size(); i++) {
            boolean sel = (i == selectedIdx);
            Button b = btns.get(i);
            b.setBackground(roundBg(
                    sel ? Color.parseColor("#E65100") : Color.parseColor("#20232A"),
                    sel ? Color.parseColor("#FFB74D") : Color.parseColor("#353B46"),
                    8));
            b.setTextColor(sel ? Color.WHITE : Color.parseColor("#B0BEC5"));
        }
    }
}
