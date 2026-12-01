#结合 URL 状态保持，实现了美观的登录界面和鉴权拦截
import streamlit as st
from db_manager import DBManager  # 如果你之前改成了 from .db_manager，请保留你的写法

def check_password():
    # 1. 检查网址 URL 中是否带有登录状态的参数
    if st.query_params.get("logged_in") == "true":
        st.session_state['logged_in'] = True
        if 'username' not in st.session_state:
            st.session_state['username'] = st.query_params.get("user", "admin")

    # 2. 初始化 Session
    if 'logged_in' not in st.session_state:
        st.session_state['logged_in'] = False

    # 3. 如果已登录，直接放行
    if st.session_state['logged_in']:
        return True

    # 4. 美化页面：只隐藏侧边栏和调整间距
    st.markdown("""
    <style>
    [data-testid="collapsedControl"] {display: none;}
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    .block-container {
        padding-top: 5rem;
    }
    </style>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1.5, 1])

    with col2:
        st.markdown("<h1 style='text-align: center; color: #1E3A8A;'>🌍 城市建设用地监测系统</h1>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: #6B7280; margin-bottom: 40px;'>Xi'an Urban Land Monitoring System</p>", unsafe_allow_html=True)
        
        # 【核心修复】使用 Streamlit 原生的带边框容器，这会生成一个完美的卡片
        with st.container(border=True):
            st.markdown("### 🔐 管理员登录")
            st.write("") # 留点空隙
            
            db = DBManager()
            
            username = st.text_input("👤 用户名", placeholder="请输入账号 (如: admin)")
            password = st.text_input("🔑 密码", type="password", placeholder="请输入密码")
            
            st.write("") # 留点空隙
            
            if st.button("🚀 立即登录", type="primary", use_container_width=True):
                if db.verify_user(username, password):
                    st.session_state['logged_in'] = True
                    st.session_state['username'] = username
                    st.query_params["logged_in"] = "true"
                    st.query_params["user"] = username
                    st.rerun()
                else:
                    st.error("❌ 数据库验证失败，请检查账号密码")

    return False

def logout():
    """注销功能"""
    st.session_state['logged_in'] = False
    st.query_params.clear()  # 清空网址上的免死金牌
    st.rerun()