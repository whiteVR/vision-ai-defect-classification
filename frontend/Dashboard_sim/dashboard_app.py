import streamlit as st
import pandas as pd
import numpy as np
import time
from datetime import datetime

# --- 페이지 설정 ---
st.set_page_config(page_title="Vision AI 검사 시뮬레이션", layout="wide")
st.title("🏭 비전 AI 불량품 자동 분류 가상 시뮬레이션")
st.markdown("**대상 제품**: 금속 너트 (MVTec AD) | **AI 파이프라인**: EfficientNet(양불 판정) → ResNet(유형 분류) → YOLO/PatchCore(상세 탐지)")

# --- 세션 상태 초기화 (데이터 누적용) ---
if 'history' not in st.session_state:
    st.session_state.history = []
if 'is_running' not in st.session_state:
    st.session_state.is_running = False
if 'product_count' not in st.session_state:
    st.session_state.product_count = 0

# --- 사이드바: 시뮬레이션 제어 ---
with st.sidebar:
    st.header("⚙️ 시나리오 제어판")
    scenario = st.selectbox(
        "운전 시나리오 선택",
        ["정상 운전 (불량률 3%)", "불량 급증 (불량률 15%)"]
    )
    
    defect_rate = 0.15 if "15%" in scenario else 0.03
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶️ 시작", use_container_width=True):
            st.session_state.is_running = True
            st.rerun() # 버튼을 누른 즉시 화면 상태 업데이트
    with col2:
        if st.button("⏸️ 정지", use_container_width=True):
            st.session_state.is_running = False
            st.rerun()
            
    if st.button("🔄 데이터 초기화", use_container_width=True):
        st.session_state.history = []
        st.session_state.product_count = 0
        st.session_state.is_running = False
        st.rerun()

# --- 빈 공간(Placeholder) 생성 ---
metrics_placeholder = st.empty()
monitor_placeholder = st.empty()
charts_placeholder = st.empty()

# --- 시뮬레이션 로직 함수 ---
def generate_product_inspection():
    st.session_state.product_count += 1
    pid = f"NUT-{st.session_state.product_count:05d}"
    is_defect = np.random.random() < defect_rate
    
    if is_defect:
        defect_types = ["Bent (휨/변형)", "Color (변색)", "Flip (뒤집힘)", "Scratch (스크래치)"]
        result = np.random.choice(defect_types)
        inference_time = np.random.uniform(60, 95) 
    else:
        result = "Good (정상)"
        inference_time = np.random.uniform(10, 25) 
        
    return {
        "시간": datetime.now().strftime("%H:%M:%S"),
        "ID": pid,
        "판정": result,
        "추론시간(ms)": round(inference_time, 1),
        "양불": "Defect" if is_defect else "Good"
    }

# 1. 실행 중일 때만 새로운 데이터 생성
if st.session_state.is_running:
    new_data = generate_product_inspection()
    st.session_state.history.append(new_data)
    
    if len(st.session_state.history) > 100:
        st.session_state.history.pop(0)

# 2. 화면 그리기 (데이터가 하나라도 있으면 그려냅니다)
if st.session_state.history:
    df = pd.DataFrame(st.session_state.history)
    
    total = len(df)
    defect_count = len(df[df['양불'] == 'Defect'])
    current_defect_rate = (defect_count / total) * 100 if total > 0 else 0
    
    simulated_recall = np.clip(np.random.normal(99.6, 0.1), 99.0, 100.0)
    simulated_accuracy = np.clip(np.random.normal(98.5, 0.2), 97.0, 100.0)
    
    with metrics_placeholder.container():
        st.subheader("📊 시스템 성능 게이지")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("총 누적 검사 수량", f"{st.session_state.product_count} 개")
        m2.metric("최근 불량률 (100개 기준)", f"{current_defect_rate:.1f}%")
        m3.metric("가동 속도", "40.0 PPM")
        m4.metric("목표 재현율 (Recall)", f"{simulated_recall:.1f}%", ">= 99.5%")
        m5.metric("전체 정확도 (Accuracy)", f"{simulated_accuracy:.1f}%", ">= 98.0%")
        st.markdown("---")

    with monitor_placeholder.container():
        latest = st.session_state.history[-1]
        st.subheader("📷 실시간 판정 모니터 (AI 비전 검사소)")
        
        status_color = "🟢" if latest['양불'] == "Good" else "🔴"
        st.info(f"**최근 검사 제품**: {latest['ID']} | **시간**: {latest['시간']}")
        
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"### {status_color} 최종 판정\n# {latest['판정']}")
        c2.markdown(f"### ⏱️ AI 추론 시간\n# {latest['추론시간(ms)']} ms")
        c3.markdown(f"### 🤖 동작 AI 파이프라인\n" + 
                    ("EfficientNet (1단계 패스)" if latest['양불'] == "Good" else "EfficientNet → ResNet → PatchCore"))
        st.markdown("---")

    with charts_placeholder.container():
        c_left, c_right = st.columns(2)
        
        with c_left:
            st.subheader("📈 최근 검사 이력 (결함 발생)")
            trend_df = df.copy()
            trend_df['Defect'] = trend_df['양불'].apply(lambda x: 1 if x == 'Defect' else 0)
            st.line_chart(trend_df['Defect'], use_container_width=True)
            
        with c_right:
            st.subheader("📉 불량 유형별 분포 (불량 분석)")
            defects_only = df[df['양불'] == 'Defect']
            if not defects_only.empty:
                defect_counts = defects_only['판정'].value_counts()
                st.bar_chart(defect_counts, use_container_width=True)
            else:
                st.write("현재까지 발견된 불량이 없습니다.")
                
else:
    st.info("👈 좌측 사이드바에서 시나리오를 선택하고 **'시작'** 버튼을 누르면 가상 시뮬레이션이 가동됩니다.")

# 3. 브라우저에 화면을 보여준 뒤에 1.5초 쉬고 새로고침 (가장 중요한 부분!)
if st.session_state.is_running:
    time.sleep(1.5)  # 그려진 화면을 사용자가 볼 수 있도록 1.5초 대기
    st.rerun()       # 대기 후 새 데이터 처리를 위해 새로고침