import warnings
warnings.filterwarnings('ignore')
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib

st.set_page_config(page_title="Solar PV Monitoring", layout="wide", page_icon="🔆")
st.title("🔆 Solar PV – Hệ thống Giám sát & Phân loại Lỗi")

COLOR_MAP = {
    'OK':'#2ecc71','Sha':'#3498db','Clear':'#f39c12',
    'Dir':'#e74c3c','Dif':'#9b59b6','Dut_day':'#1abc9c','Num':'#e67e22',
}
LABEL_DESC = {
    'OK':'Hoạt động bình thường','Sha':'Che khuất (Shading)',
    'Clear':'Trời quang, hiệu suất thấp','Dir':'Sai hướng lắp đặt',
    'Dif':'Bức xạ khuếch tán bất thường','Dut_day':'Đứt dây / mất kết nối',
    'Num':'Lỗi số lượng module',
}

@st.cache_data
def load_data():
    df_daily   = pd.read_csv('m1_daily_results.csv')
    df_anomaly = pd.read_csv('m1_pv_anomaly_detail.csv')
    df_fault   = pd.read_csv('m2_fault_results.csv')
    df_daily['date']   = pd.to_datetime(df_daily['date'])
    df_anomaly['date'] = pd.to_datetime(df_anomaly['date'])
    df_fault['date']   = pd.to_datetime(df_fault['date'])
    return df_daily, df_anomaly, df_fault

@st.cache_resource
def load_models():
    model = joblib.load('decision_tree.pkl')
    le    = joblib.load('label_encoder.pkl')
    ref   = joblib.load('reference.pkl')
    return model, le, ref

df_daily, df_anomaly, df_fault = load_data()
model_dt, le, ref = load_models()

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Tổng quan hệ thống",
    "⚡ Module 1 – Phát hiện bất thường",
    "🔍 Module 2 – Phân loại lỗi",
    "🔮 Dự đoán real-time",
])

# ══════════════════════════════════════════
# TAB 1 — TỔNG QUAN
# ══════════════════════════════════════════
with tab1:
    st.subheader("Tổng quan hệ thống PV")
    total_days   = df_daily['date'].nunique()
    anomaly_days = df_anomaly[df_anomaly['anomaly']==1]['date'].nunique()
    fault_count  = len(df_fault[df_fault['pred']!='OK'])
    ok_pct       = round(len(df_fault[df_fault['pred']=='OK'])/len(df_fault)*100,1)

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("📅 Tổng số ngày",       f"{total_days}")
    c2.metric("⚠️ Ngày có bất thường", f"{anomaly_days}")
    c3.metric("❌ Lượt lỗi M2",        f"{fault_count:,}")
    c4.metric("✅ Tỷ lệ OK",           f"{ok_pct}%")
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Module 1 — Số ngày bất thường theo PV String**")
        pv_anom = df_anomaly[df_anomaly['anomaly']==1].groupby('pv_string').size().sort_values(ascending=False)
        fig,ax = plt.subplots(figsize=(7,4))
        ax.bar(pv_anom.index, pv_anom.values, color='#e74c3c', edgecolor='white')
        ax.set_xlabel("PV String"); ax.set_ylabel("Số ngày bất thường")
        ax.set_title("Số ngày bất thường từng PV String")
        ax.spines[['top','right']].set_visible(False)
        plt.xticks(rotation=45, fontsize=7)
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.markdown("**Module 2 — Phân phối loại lỗi**")
        counts = df_fault['pred'].value_counts()
        pct    = (counts/counts.sum()*100).round(1)
        colors = [COLOR_MAP.get(l,'#95a5a6') for l in counts.index]
        fig2,ax2 = plt.subplots(figsize=(7,4))
        bars = ax2.bar(counts.index, counts.values, color=colors, edgecolor='white')
        for bar,p,v in zip(bars,pct.values,counts.values):
            ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(counts.values)*0.01,
                     f'{p}%', ha='center', fontsize=8, fontweight='bold')
        ax2.set_xlabel("Loại lỗi"); ax2.set_ylabel("Số lần")
        ax2.set_title("Phân phối loại lỗi toàn hệ thống")
        ax2.spines[['top','right']].set_visible(False)
        lp = [mpatches.Patch(color=COLOR_MAP.get(l,'#95a5a6'),
              label=f"{l} – {LABEL_DESC.get(l,'')}") for l in counts.index]
        ax2.legend(handles=lp, fontsize=7, bbox_to_anchor=(1.01,1), loc='upper left')
        plt.tight_layout()
        st.pyplot(fig2)

# ══════════════════════════════════════════
# TAB 2 — MODULE 1
# ══════════════════════════════════════════
with tab2:
    st.subheader("Module 1 – Phát hiện bất thường năng lượng PV")
    pv_list = sorted(df_anomaly['pv_string'].unique())
    sel_pv  = st.selectbox("Chọn PV String", pv_list)
    df_pv   = df_anomaly[df_anomaly['pv_string']==sel_pv].copy()

    n_anom   = int(df_pv['anomaly'].sum())
    n_total  = len(df_pv)
    loss_kwh = (df_pv['energy_expected']-df_pv['energy_actual']).clip(lower=0).sum()

    m1,m2,m3 = st.columns(3)
    m1.metric("Tổng ngày", n_total)
    m2.metric("Ngày bất thường", n_anom)
    m3.metric("Tổn thất ước tính", f"{loss_kwh:.1f} kWh")
    st.markdown("---")

    fig,ax = plt.subplots(figsize=(13,4))
    ax.plot(df_pv['date'], df_pv['energy_expected'],
            label='Kỳ vọng', color='#3498db', linewidth=1.5, linestyle='--')
    ax.plot(df_pv['date'], df_pv['energy_actual'],
            label='Thực tế', color='#2ecc71', linewidth=1.5)
    anom_days = df_pv[df_pv['anomaly']==1]
    ax.scatter(anom_days['date'], anom_days['energy_actual'],
               color='#e74c3c', s=25, zorder=5, label='Bất thường')
    ax.set_title(f"Năng lượng thực tế vs kỳ vọng – {sel_pv}", fontsize=12)
    ax.set_xlabel("Ngày"); ax.set_ylabel("Năng lượng (kWh)")
    ax.legend(); ax.spines[['top','right']].set_visible(False)
    plt.xticks(rotation=45); plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")
    st.subheader(f"📋 Danh sách ngày bất thường – {sel_pv}")
    df_show = df_pv[df_pv['anomaly']==1].copy()
    df_show['date'] = pd.to_datetime(df_show['date']).dt.strftime('%Y-%m-%d')
    df_show = df_show.sort_values('date', ascending=False).reset_index(drop=True)
    st.write(f"Tổng: **{len(df_show)}** ngày bất thường")
    st.dataframe(df_show[['date','energy_actual','energy_expected',
                           'residual_pct','z_score']], use_container_width=True, height=350)

    st.markdown("---")
    st.subheader("☀️ Sunshine Hours & Tổng năng lượng theo ngày")
    fig2,ax1 = plt.subplots(figsize=(13,4))
    ax2b = ax1.twinx()
    ax1.bar(df_daily['date'], df_daily['sunshine_hours'],
            color='#f39c12', alpha=0.5, label='Sunshine hours', width=1)
    ax2b.plot(df_daily['date'], df_daily['total_energy_kwh'],
              color='#2c5f8a', linewidth=1.5, label='Tổng energy (kWh)')
    ax1.set_ylabel("Giờ chiếu sáng", color='#f39c12')
    ax2b.set_ylabel("Tổng năng lượng (kWh)", color='#2c5f8a')
    ax1.set_title("Sunshine Hours & Tổng năng lượng hệ thống")
    lines1,labels1 = ax1.get_legend_handles_labels()
    lines2,labels2 = ax2b.get_legend_handles_labels()
    ax1.legend(lines1+lines2, labels1+labels2, loc='upper left')
    plt.tight_layout(); st.pyplot(fig2)

# ══════════════════════════════════════════
# TAB 3 — MODULE 2
# ══════════════════════════════════════════
with tab3:
    st.subheader("Module 2 – Phân loại nguyên nhân lỗi")
    sub1,sub2,sub3 = st.tabs(["📊 Tổng quan","🔍 Theo PV String","📅 Theo thời gian"])

    with sub1:
        counts = df_fault['pred'].value_counts()
        total  = counts.sum()
        pct    = (counts/total*100).round(1)

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Tổng mẫu",   f"{total:,}")
        c2.metric("✅ OK",      f"{counts.get('OK',0):,}")
        c3.metric("⚠️ Có lỗi", f"{total-counts.get('OK',0):,}")
        c4.metric("Số loại lỗi", df_fault['pred'].nunique())

        colors = [COLOR_MAP.get(l,'#95a5a6') for l in counts.index]
        fig,ax = plt.subplots(figsize=(9,4))
        bars = ax.bar(counts.index, counts.values, color=colors, edgecolor='white', width=0.6)
        for bar,p,v in zip(bars,pct.values,counts.values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(counts.values)*0.015,
                    f'{p}%\n({v:,})', ha='center', fontsize=9, fontweight='bold')
        ax.set_title("Phân phối loại lỗi toàn hệ thống", fontsize=13)
        ax.set_xlabel("Loại lỗi"); ax.set_ylabel("Số lần")
        ax.spines[['top','right']].set_visible(False)
        ax.set_ylim(0, max(counts.values)*1.2)
        lp = [mpatches.Patch(color=COLOR_MAP.get(l,'#95a5a6'),
              label=f"{l} – {LABEL_DESC.get(l,'')} ({pct[l]}%)") for l in counts.index]
        ax.legend(handles=lp, bbox_to_anchor=(1.01,1), loc='upper left', fontsize=9)
        plt.tight_layout(); st.pyplot(fig)

        st.markdown("---")
        st.subheader("📋 Bảng thống kê")
        summary = pd.DataFrame({
            'Loại lỗi': counts.index,
            'Mô tả':    [LABEL_DESC.get(l,'') for l in counts.index],
            'Số lần':   counts.values,
            'Tỷ lệ (%)': pct.values,
        }).reset_index(drop=True)
        st.dataframe(summary, use_container_width=True)

        st.markdown("---")
        st.subheader("🗓️ Danh sách ngày có lỗi")
        df_f = df_fault[df_fault['pred']!='OK'].copy()
        df_f['date'] = df_f['date'].dt.strftime('%Y-%m-%d')
        col_f1,col_f2 = st.columns(2)
        with col_f1:
            sel_types = st.multiselect("Lọc loại lỗi",
                sorted(df_f['pred'].unique()), default=sorted(df_f['pred'].unique()))
        with col_f2:
            date_r = st.date_input("Lọc ngày",
                value=(pd.to_datetime(df_f['date']).min(),
                       pd.to_datetime(df_f['date']).max()), key='m2_date')
        df_f = df_f[df_f['pred'].isin(sel_types)]
        if len(date_r)==2:
            df_f = df_f[(df_f['date']>=str(date_r[0]))&(df_f['date']<=str(date_r[1]))]
        st.write(f"Tổng: **{len(df_f):,}** dòng")
        st.dataframe(df_f[['date','string','nhom','mppt','pred','prob',
                            'tmax','ux_utb','di_max','du_max','delta_v']],
                     use_container_width=True, height=400)

    with sub2:
        sel_str = st.selectbox("Chọn PV String", sorted(df_fault['string'].unique()))
        df_s    = df_fault[df_fault['string']==sel_str].copy()
        s_cnt   = df_s['pred'].value_counts()
        s_pct   = (s_cnt/s_cnt.sum()*100).round(1)

        cols_m = st.columns(min(len(s_cnt),5))
        for i,(lbl,cnt) in enumerate(s_cnt.items()):
            cols_m[i%5].metric(lbl, cnt, f"{s_pct[lbl]}%")

        fig3,ax3 = plt.subplots(figsize=(7,3))
        c3 = [COLOR_MAP.get(l,'#95a5a6') for l in s_cnt.index]
        bars3 = ax3.bar(s_cnt.index, s_cnt.values, color=c3, edgecolor='white', width=0.5)
        for bar,p,v in zip(bars3,s_pct.values,s_cnt.values):
            ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(s_cnt.values)*0.015,
                     f'{p}%\n({v})', ha='center', fontsize=9, fontweight='bold')
        ax3.set_title(f"Phân loại lỗi – PV String {sel_str}", fontsize=12)
        ax3.spines[['top','right']].set_visible(False)
        ax3.set_ylim(0, max(s_cnt.values)*1.2)
        lp = [mpatches.Patch(color=COLOR_MAP.get(l,'#95a5a6'),
              label=f"{l} – {LABEL_DESC.get(l,'')} ({s_pct[l]}%)") for l in s_cnt.index]
        ax3.legend(handles=lp, bbox_to_anchor=(1.01,1), loc='upper left', fontsize=8)
        plt.tight_layout(); st.pyplot(fig3)

        df_s['date'] = df_s['date'].dt.strftime('%Y-%m-%d')
        sel_f = st.multiselect("Lọc loại lỗi",
            sorted(df_s['pred'].unique()), default=sorted(df_s['pred'].unique()), key='sub2_f')
        df_s = df_s[df_s['pred'].isin(sel_f)].sort_values('date',ascending=False).reset_index(drop=True)
        st.write(f"Tổng: **{len(df_s)}** ngày")
        st.dataframe(df_s[['date','pred','prob','tmax','thr',
                            'ux_utb','di_max','du_max','delta_v']],
                     use_container_width=True, height=400)

    with sub3:
        daily_fault = df_fault.groupby(['date','pred']).size().unstack(fill_value=0)
        fig4,ax4 = plt.subplots(figsize=(13,5))
        for col in daily_fault.columns:
            ax4.plot(daily_fault.index, daily_fault[col],
                     label=f"{col} – {LABEL_DESC.get(col,'')}",
                     color=COLOR_MAP.get(col,'#95a5a6'), linewidth=1.5)
        ax4.set_title("Số lần xuất hiện từng loại lỗi theo ngày", fontsize=13)
        ax4.set_xlabel("Ngày"); ax4.set_ylabel("Số lần")
        ax4.spines[['top','right']].set_visible(False)
        ax4.legend(bbox_to_anchor=(1.01,1), loc='upper left', fontsize=9)
        plt.tight_layout(); st.pyplot(fig4)

        st.markdown("---")
        st.subheader("🔴 Top 10 ngày nhiều lỗi nhất")
        df_bad   = df_fault[df_fault['pred']!='OK'].copy()
        top_days = (df_bad.groupby('date').size()
                    .sort_values(ascending=False).head(10).reset_index())
        top_days.columns = ['Ngày','Số lỗi']
        top_days['Ngày'] = top_days['Ngày'].dt.strftime('%Y-%m-%d')
        fig5,ax5 = plt.subplots(figsize=(8,4))
        bars5 = ax5.barh(top_days['Ngày'][::-1], top_days['Số lỗi'][::-1],
                         color='#e74c3c', edgecolor='white')
        for bar,v in zip(bars5, top_days['Số lỗi'][::-1]):
            ax5.text(bar.get_width()+0.2, bar.get_y()+bar.get_height()/2,
                     str(v), va='center', fontsize=10, fontweight='bold')
        ax5.set_title("Top 10 ngày nhiều lỗi nhất")
        ax5.spines[['top','right']].set_visible(False)
        plt.tight_layout(); st.pyplot(fig5)
        st.dataframe(top_days, use_container_width=True)

        st.markdown("---")
        st.subheader("📋 Chi tiết lỗi ngày cụ thể")
        sel_date = st.selectbox("Chọn ngày",
            sorted(df_fault['date'].dt.strftime('%Y-%m-%d').unique(), reverse=True))
        df_date = df_fault[df_fault['date'].dt.strftime('%Y-%m-%d')==sel_date].copy()
        df_date = df_date.sort_values('string').reset_index(drop=True)
        st.write(f"Ngày **{sel_date}** — **{len(df_date)}** PV string")
        st.dataframe(df_date[['string','nhom','mppt','pred','prob',
                               'tmax','ux_utb','di_max','du_max','delta_v']],
                     use_container_width=True)

# ══════════════════════════════════════════
# TAB 4 — DỰ ĐOÁN REAL-TIME
# ══════════════════════════════════════════
with tab4:
    st.subheader("🔮 Dự đoán real-time – Upload dữ liệu sensor mới")
    st.info("""
    **Hướng dẫn:** Upload file CSV dữ liệu sensor mới (5-phút).
    App sẽ tự động tính 6 biến và dự đoán loại lỗi từng PV string.
    File cần có cột: `DC Current PvPVx(A)`, `DC Voltage PvPVx(V)`,
    `DC Power PvPVx(W)`, `DC Voltage PvMPPTx(V)`, cột thời gian.
    """)

    uploaded = st.file_uploader("Upload file CSV dữ liệu sensor", type=['csv'])

    if uploaded:
        df_new = pd.read_csv(uploaded)
        st.success(f"✅ Đọc được {len(df_new):,} dòng, {len(df_new.columns)} cột")

        time_col = next((c for c in df_new.columns if 'time' in c.lower()), None)
        if not time_col:
            st.error("Không tìm thấy cột thời gian!")
            st.stop()

        df_new[time_col] = pd.to_datetime(df_new[time_col])
        df_new['hour']   = df_new[time_col].dt.hour
        df_new['date']   = df_new[time_col].dt.date

        active_strings = ref['active_strings']
        mppt_map       = ref['mppt_map']
        nhom1          = ref['nhom1']
        nhom2          = ref['nhom2']
        thr_n1         = ref['thr_n1']
        thr_n2         = ref['thr_n2']
        thr_du         = ref['thr_du']
        P_str_Wp       = ref['P_str_Wp']
        P_str19        = ref['P_str19']
        feature_cols   = ref['feature_cols']
        delta_t        = 5 / 60

        try:
            records = []
            for ngay in sorted(df_new['date'].unique()):
                df_work = df_new[(df_new['date']==ngay)&(df_new['hour'].between(8,16))].copy()
                if len(df_work) < 10:
                    continue
                for i in active_strings:
                    p     = P_str19 if i==19 else P_str_Wp
                    i_col = f'DC Current PvPV{i}(A)'
                    v_col = f'DC Voltage PvPV{i}(V)'
                    p_col = f'DC Power PvPV{i}(W)'
                    if i_col not in df_work.columns:
                        continue

                    nhom   = 'A' if i in nhom1 else 'B'
                    thr    = thr_n1 if i in nhom1 else thr_n2
                    mppt_i = next((m for m,v in mppt_map.items() if i in v), None)
                    if not mppt_i:
                        continue

                    tmax = df_work[p_col].sum()*delta_t/p if p_col in df_work.columns else 0

                    ref_grp  = [j for j in (nhom1 if i in nhom1 else nhom2) if j!=i]
                    r_list   = [df_work[i_col].corr(df_work[f'DC Current PvPV{j}(A)'])
                                for j in ref_grp if f'DC Current PvPV{j}(A)' in df_work.columns]
                    r_list   = [r for r in r_list if not np.isnan(r)]
                    r_I_nhom = round(np.mean(r_list),3) if r_list else 0.0

                    v_mppt_col = f'DC Voltage PvMPPT{mppt_i}(V)'
                    nhom_ref   = nhom1 if i in nhom1 else nhom2
                    nhom_mppt  = [m for m in mppt_map if any(s in nhom_ref for s in mppt_map[m])
                                  and f'DC Voltage PvMPPT{m}(V)' in df_work.columns]
                    utb_vals   = [df_work[f'DC Voltage PvMPPT{m}(V)'].mean() for m in nhom_mppt]
                    utb_nhom   = np.nanmean(utb_vals) if utb_vals else None
                    ux_utb     = (df_work[v_mppt_col].mean()/utb_nhom
                                  if utb_nhom and utb_nhom>0 and v_mppt_col in df_work.columns
                                  else 1.0)

                    di_max  = (df_work[i_col].diff()/delta_t).abs().max() if i_col in df_work.columns else 0
                    du_max  = (df_work[v_col].diff()/delta_t).abs().max() if v_col in df_work.columns else 0

                    v_mean  = df_work[v_col].mean() if v_col in df_work.columns else 0
                    v_list  = [df_work[f'DC Voltage PvPV{j}(V)'].mean()
                               for j in (nhom1 if i in nhom1 else nhom2)
                               if j!=i and f'DC Voltage PvPV{j}(V)' in df_work.columns]
                    v_ref   = np.nanmean(v_list) if v_list else None
                    delta_v = abs(v_mean-v_ref)/v_ref*100 if v_ref and v_ref>0 else 0.0

                    partners = mppt_map.get(mppt_i,[])
                    is_dir   = 1 if len(set(['A' if p_ in nhom1 else 'B' for p_ in partners]))>1 else 0

                    records.append({
                        'date':ngay,'string':i,'nhom':nhom,'mppt':mppt_i,
                        'tmax':round(tmax,3),'thr':round(thr,3),
                        'r_I_nhom':r_I_nhom,'ux_utb':round(ux_utb,3),
                        'di_max':round(di_max,2),'du_max':round(du_max,2),
                        'delta_v':round(delta_v,2),'is_dir':is_dir,
                    })

            df_calc = pd.DataFrame(records)
            df_calc['r_I_nhom'] = df_calc['r_I_nhom'].fillna(0.0)

            df_dir    = df_calc[df_calc['is_dir']==1].copy()
            df_no_dir = df_calc[df_calc['is_dir']==0].copy()
            df_dir['pred'] = 'Dir'; df_dir['prob'] = 1.0

            if len(df_no_dir)>0:
                X = df_no_dir[feature_cols]
                df_no_dir['pred'] = le.inverse_transform(model_dt.predict(X))
                df_no_dir['prob'] = model_dt.predict_proba(X).max(axis=1)

            df_result = pd.concat([df_dir,df_no_dir]).sort_values(['date','string']).reset_index(drop=True)

            st.markdown("---")
            st.subheader("📊 Kết quả dự đoán")
            r1,r2,r3 = st.columns(3)
            r1.metric("Tổng string", len(df_result))
            r2.metric("✅ OK",       len(df_result[df_result['pred']=='OK']))
            r3.metric("⚠️ Lỗi",     len(df_result[df_result['pred']!='OK']))

            pred_cnt = df_result['pred'].value_counts()
            fig6,ax6 = plt.subplots(figsize=(7,3))
            colors6 = [COLOR_MAP.get(l,'#95a5a6') for l in pred_cnt.index]
            ax6.bar(pred_cnt.index, pred_cnt.values, color=colors6, edgecolor='white')
            ax6.set_title("Phân phối kết quả dự đoán")
            ax6.spines[['top','right']].set_visible(False)
            plt.tight_layout(); st.pyplot(fig6)

            df_result['date'] = df_result['date'].astype(str)
            st.dataframe(df_result[['date','string','nhom','mppt','pred','prob',
                                    'tmax','ux_utb','di_max','du_max','delta_v']],
                         use_container_width=True, height=400)

            csv = df_result.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Tải kết quả CSV", csv, "ket_qua_du_doan.csv", "text/csv")

        except Exception as e:
            st.error(f"Lỗi khi tính toán: {e}")
    else:
        st.markdown("👆 Upload file CSV dữ liệu sensor để bắt đầu dự đoán!")
