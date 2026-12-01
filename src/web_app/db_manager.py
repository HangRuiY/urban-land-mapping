#连接本地 MySQL 数据库，用于验证管理员账号，并实现用户操作日志的记录。
import pymysql
import streamlit as st
import os
class DBManager:
    def __init__(self):
        # 这里的参数根据你本地 MySQL 的实际配置修改
        self.config = {
            "host": "localhost",
            "user": "root",
            #"password": "20040107",  # <--- 请务必修改这里
            "password": os.environ["LAND_USE_DB_PASSWORD"],
            "database": "land_use_system",
            "charset": "utf8mb4"
        }

    def get_connection(self):
        return pymysql.connect(**self.config)

    # 验证登录
    def verify_user(self, username, password):
        conn = self.get_connection()
        try:
            with conn.cursor() as cursor:
                sql = "SELECT * FROM users WHERE username=%s AND password=%s"
                cursor.execute(sql, (username, password))
                return cursor.fetchone() is not None
        finally:
            conn.close()

    # 记录日志
    def add_log(self, username, op_type, season):
        conn = self.get_connection()
        try:
            with conn.cursor() as cursor:
                sql = "INSERT INTO operation_logs (username, operation_type, target_season) VALUES (%s, %s, %s)"
                cursor.execute(sql, (username, op_type, season))
            conn.commit()
        finally:
            conn.close()