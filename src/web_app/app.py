#基于 Streamlit 编写的 B/S 架构网页主程序，集成了侧边栏导航和全部的五大可视化交互模块
import streamlit as st
import os
import pandas as pd
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  #解除超大图片的安全限制
import utils
import auth  # 导入登录模块

from db_manager import DBManager  #引入数据库管理器
# 初始化数据库管理器实例
db_metrics = DBManager()        #实例化对象

# --- 页面基础设置 ---
st.set_page_config(page_title="西安城市建设用地监测系统", page_icon="🏙️", layout="wide")

# ===========================
# 需求 1: 用户登录
# ===========================
if not auth.check_password():
    st.stop()  # 如果没登录，停止执行后续代码

# --- 登录后的侧边栏 ---
st.sidebar.title("🏙️ 功能导航")
# 从 session_state 中动态获取当前成功登录的用户名，如果没有则兜底显示 "Admin"
current_user = st.session_state.get('username', 'Admin')
st.sidebar.markdown(f"当前用户: **{current_user}**")
if st.sidebar.button("注销退出"):
    st.session_state['logged_in'] = False
    # 【新增】注销时，把网址后面的参数全部清空
    st.query_params.clear() 
    st.rerun()

st.sidebar.divider()


# 菜单选择
menu = st.sidebar.radio(
    "选择功能模块", 
    ["系统首页", "数据管理", "自动提取", "变化监测", "统计分析"]
)

# ===========================
# 模块: 系统首页
# ===========================
if menu == "系统首页":
    st.title("🚀 西安市城市建设用地监测系统")
    st.success("欢迎进入系统！系统运行状态正常。")
    st.markdown("""
    ### 系统简介
    本系统基于深度学习（U-Net）与多时相遥感影像，实现对西安市建设用地的**自动化提取**与**时空变化监测**。
    
    #### 核心能力：
    1. **数据管理**：支持遥感影像上传与查询。
    2. **智能提取**：一键生成建设用地分布图。
    3. **动态监测**：自动识别城市扩张区域。
    4. **决策支持**：提供详细的面积统计报表导出。
    """)
    
    # 展示一下效果图作为门面
    st.image(utils.get_stats_chart_path(), caption="2025年城市扩张趋势预览", use_container_width=True)

# ===========================
# 需求 2: 数据管理 (导入/存储/查询)
# ===========================
elif menu == "数据管理":
    st.title("📂 遥感影像数据管理")
    
    tab1, tab2 = st.tabs(["数据列表查询", "影像上传导入"])
    
    with tab1:
        st.subheader("已入库影像列表")
        files = utils.list_raw_files()
        
        if files:
            # 1. 显示现有文件列表
            df_files = pd.DataFrame(files, columns=["文件名"])
            st.dataframe(df_files, use_container_width=True)
            st.info(f"共检测到 {len(files)} 期遥感影像数据。")
            
            # 2. 新增：删除文件交互区
            st.markdown("---")
            st.subheader("🗑️ 删除影像数据")
            
            # 使用列布局，让下拉框和按钮在一行排布
            col_sel, col_btn = st.columns([3, 1])
            
            with col_sel:
                # 下拉框选择要删除的文件
                file_to_delete = st.selectbox("请选择需要移除的文件（谨慎操作）", files)
                
            with col_btn:
                #让按钮和下拉框对齐
                st.write("") 
                st.write("")
                # type="primary" 默认是红色/主题色，起到警示作用
                if st.button("删除选定影像及相关数据", type="primary", use_container_width=True):
                    #全新的彻底清除函数
                    if utils.delete_season_data(file_to_delete):
                        st.success(f"已彻底删除 {file_to_delete} 及其所有衍生结果！")
                        st.rerun() 
                    else:
                        st.error("删除失败。")
        else:
            st.warning("暂无数据。")

    with tab2:
        st.subheader("导入新影像")
        uploaded_file = st.file_uploader("请上传 TIF 格式遥感影像", type=["tif", "tiff"])
        if uploaded_file is not None:
            save_path = utils.save_uploaded_file(uploaded_file)
            st.success(f"文件已成功保存至: {save_path}")

# ===========================
# 需求 3 & 6: 自动提取 & 可视化展示
# ===========================
elif menu == "自动提取":
    st.title("🗺️ 建设用地自动提取")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.subheader("参数设置")
        
        # 1. 动态读取 data/raw_tif 下所有的 tif 文件
        raw_files = utils.list_raw_files()
        season_options = [f.replace('.tif', '') for f in raw_files if f.endswith('.tif')]
        # 排序一下，让列表看起来整齐
        season_options.sort() 
        
        if not season_options:
            st.warning("暂无原始影像数据，请先在数据管理中导入。")
            st.stop()
            
        season = st.selectbox("选择待提取的影像", season_options)
        
        # 2. 真实触发模型推理
        if st.button("开始提取", type="primary", use_container_width=True):
            with st.spinner(f'正在对 {season} 进行全幅语义分割，耗时较长请耐心等待...'):
                import sys
                sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
                # 导入你写好的预测和可视化函数
                from src.model.predict_full_scene import predict_large_image
                from src.visualization.tif_visual import visualize_prediction
                
                # 执行预测并上色
                predict_large_image(season)
                visualize_prediction(season)
            
            # 【新增】解译成功后，向数据库写入一条操作日志
            current_user = st.session_state.get('username', 'admin')
            db_metrics.add_log(username=current_user, op_type="自动提取", season=season)
            st.success("提取与可视化完成！")
            
        st.info("**图例说明**\n\n🟥 红色：建设用地\n🟩 绿色：非建设用地\n🟦 蓝色：水体")
        
        # 结果导出按钮
        img_path = utils.get_visualization_path(season)
        if os.path.exists(img_path):
            with open(img_path, "rb") as file:
                st.download_button(
                    label="📥 导出提取结果 (PNG)",
                    data=file,
                    file_name=f"{season}_extraction.png",
                    mime="image/png",
                    use_container_width=True
                )

    with col2:
        st.subheader("提取结果可视化")
        if os.path.exists(img_path):
            image = Image.open(img_path)
            st.image(image, caption=f"{season} 建设用地提取结果", use_container_width=True)
        else:
            st.warning("该影像尚未进行提取，请点击左侧“开始提取”按钮。")

# ===========================
# 需求 4: 变化监测
# ===========================
elif menu == "变化监测":
    st.title("🔍 建设用地变化自动识别")
    
    col1, col2 = st.columns([1, 3])
    with col1:
        st.subheader("选择监测时段")
        
        # 动态获取已经成功生成预测结果(_pred.tif)的季度
        pred_dir = os.path.join(utils.DATA_PATHS["results"], "prediction_tif")
        if os.path.exists(pred_dir):
            pred_files = [f.replace('_pred.tif', '') for f in os.listdir(pred_dir) if f.endswith('_pred.tif')]
            pred_files.sort()
        else:
            pred_files = []

        if len(pred_files) < 2:
            st.warning("至少需要完成两个不同时期影像的提取，才能进行变化对比！")
            st.stop()
            
        start_s = st.selectbox("选择前期影像", pred_files, index=0)
        end_s = st.selectbox("选择后期影像", pred_files, index=min(1, len(pred_files)-1))
        
        if st.button("开始对比计算", type="primary", use_container_width=True):
            with st.spinner('正在进行像素级空间变化分析...'):
                import sys
                sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
                from src.change_detection.pixel_cd import detect_change
                
                # 调用你的变化检测算法
                detect_change(start_s, end_s)

            current_user = st.session_state.get('username', 'admin')
            db_metrics.add_log(username=current_user, op_type="变化监测", season=f"{start_s}至{end_s}")
            st.success("变化分析完成！")
        
        st.markdown("---")
        st.markdown("**变化类型说明**")
        st.error("🟥 扩张区域 (新增建设用地)")
        st.info("🟦 缩减区域 (拆迁/复绿)")
        
        change_path = utils.get_change_map_path(start_s, end_s)
        if os.path.exists(change_path):
            with open(change_path, "rb") as file:
                st.download_button(
                    label="📥 导出对比图 (PNG)",
                    data=file,
                    file_name=f"change_{start_s}_{end_s}.png",
                    mime="image/png",
                    use_container_width=True
                )

    with col2:
        st.subheader("空间变化分布图")
        if os.path.exists(change_path):
            image = Image.open(change_path)
            st.image(image, caption=f"{start_s} 至 {end_s} 变化监测结果", use_container_width=True)
        else:
            st.info("尚未生成该时段的对比结果，请点击“开始对比计算”。")

    st.divider() # 画一条分割线
    st.subheader("📍 经纬度细节精准对比 (Geographic ROI)")
    
    # 1. 坐标输入区
    col_lon, col_lat, col_size = st.columns(3)
    with col_lon:
        # 西安市中心大约在 108.9 度
        lon_input = st.number_input("目标经度 (Longitude)", value=108.9340, format="%.4f")
    with col_lat:
        # 西安市中心大约在 34.2 度
        lat_input = st.number_input("目标纬度 (Latitude)", value=34.1560, format="%.4f")
    with col_size:
        c_size = st.select_slider("查看窗口大小 (像素)", options=[256, 512, 1024], value=512)

    # 2. 自动转换与展示逻辑
    if st.button("定位并查看细节对比", type="primary"):
        # 调用工具函数进行转换
        x_calc, y_calc = utils.latlon_to_pixel(start_s, lon_input, lat_input)
        
        if x_calc is not None:
            st.success(f"🎯 坐标定位成功！对应像素坐标为: X={x_calc}, Y={y_calc}")
            
            with st.spinner("正在从 TB 级原始影像中提取局部切片..."):
                crop_q1 = utils.get_roi_crop(start_s, x_calc, y_calc, c_size)
                crop_q2 = utils.get_roi_crop(end_s, x_calc, y_calc, c_size)
            
            if crop_q1 and crop_q2:
                col_img1, col_img2 = st.columns(2)
                with col_img1:
                    st.image(crop_q1, caption=f"{start_s} 时期细节图", use_container_width=True)
                with col_img2:
                    st.image(crop_q2, caption=f"{end_s} 时期细节图", use_container_width=True)
            else:
                st.error("读取局部影像失败。")
        else:
            st.error("无法转换经纬度。请确认坐标是否在西安市遥感影像范围内。")

# ===========================
# 需求 5 & 7: 统计分析 & 报表导出
# ===========================
elif menu == "统计分析":
    st.title("📊 统计分析与报表")
    
    # 同时读取两份数据
    chart_path = utils.get_stats_chart_path()
    df_area = utils.load_stats_data()             # 季度总面积统计
    df_change = utils.load_change_report_data()   # 变化率与净增统计
    
    col1, col2 = st.columns([1, 1.2]) # 右侧稍微放宽一点展示多列数据
    
    with col1:
        st.subheader("面积变化趋势图")
        
        # 刷新按钮
        if st.button("🔄 重新生成统计报表", use_container_width=True):
            with st.spinner("正在扫描所有数据并重新绘图..."):
                import sys
                sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
                from src.analysis.plot_trend import calculate_total_area_per_season, plot_chart
                
                df_new = calculate_total_area_per_season()
                if not df_new.empty:
                    df_new.to_csv(utils.get_stats_csv_path(), index=False)
                    plot_chart(df_new)
            st.rerun() 
            
        if os.path.exists(chart_path):
            st.image(chart_path, use_container_width=True)
        else:
            st.warning("趋势图未生成，请点击上方按钮生成。")
            
    with col2:
        st.subheader("详细统计报表")
        
        # 使用 Tabs 将两份报表分开展示，显得更专业
        tab1, tab2 = st.tabs(["📈 季度总面积统计", "🔄 变化率监测报表"])
        
        # --- 标签页 1：基础面积 ---
        with tab1:
            if df_area is not None:
                st.dataframe(df_area.style.highlight_max(subset=['Area_km2'], color='#ffcccb'), use_container_width=True)
                st.markdown("### 结论摘要")
                max_area = df_area['Area_km2'].max()
                max_season = df_area.loc[df_area['Area_km2'].idxmax(), 'Season']
                st.success(f"✅ 建设用地面积峰值出现在 **{max_season}**，达到 **{max_area:.2f} km²**。")
                
                csv_area = df_area.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 导出面积报表 (CSV)",
                    data=csv_area,
                    file_name="area_stats.csv",
                    mime="text/csv",
                    type="primary"
                )
            else:
                st.error("未找到面积统计数据。")
                
        # --- 标签页 2：我们刚写的新报表（带变化率） ---
        with tab2:
            if df_change is not None:
                # 高亮显示变化率最大的一行 (淡绿色)
                st.dataframe(df_change.style.highlight_max(subset=['Change_Rate_%'], color='lightgreen'), use_container_width=True)
                
                st.markdown("### 变化率摘要")
                if not df_change.empty:
                    max_rate = df_change['Change_Rate_%'].max()
                    max_period = df_change.loc[df_change['Change_Rate_%'].idxmax(), 'Period']
                    st.info(f"🚀 城市扩张最快时期为 **{max_period}**，增长率达 **{max_rate}%**。")
                
                csv_change = df_change.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 导出变化率报表 (CSV)",
                    data=csv_change,
                    file_name="change_report.csv",
                    mime="text/csv",
                    type="primary"
                )
            else:
                st.warning("未找到变化率数据！请先在左侧菜单的“变化监测”模块中执行对比计算。")
#streamlit run src/web_app/app.py
#streamlit run src/web_app/app.py --server.maxUploadSize 2048