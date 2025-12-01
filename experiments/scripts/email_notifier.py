#!/usr/bin/env python3
"""
Email Notification System for Experiment Completion
支持多种邮件服务：Gmail, QQ邮箱, 163邮箱, Outlook等
"""

import smtplib
import json
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
import os

class EmailNotifier:
    """邮件通知器"""

    # 常见邮箱SMTP服务器配置
    SMTP_CONFIGS = {
        'gmail': {'server': 'smtp.gmail.com', 'port': 587},
        'qq': {'server': 'smtp.qq.com', 'port': 587},
        '163': {'server': 'smtp.163.com', 'port': 25},
        'outlook': {'server': 'smtp-mail.outlook.com', 'port': 587},
        'sina': {'server': 'smtp.sina.com', 'port': 587},
    }

    def __init__(self, config_file='email_config.json'):
        """
        初始化邮件通知器

        config_file格式:
        {
            "provider": "gmail",  # 或 "qq", "163", "outlook", "custom"
            "smtp_server": "smtp.gmail.com",  # 如果provider是custom
            "smtp_port": 587,
            "sender_email": "your-email@gmail.com",
            "sender_password": "your-app-password",
            "receiver_email": "receiver@example.com"
        }
        """
        self.config_file = config_file
        self.load_config()

    def load_config(self):
        """加载配置"""
        if os.path.exists(self.config_file):
            with open(self.config_file, 'r') as f:
                config = json.load(f)

            provider = config.get('provider', 'custom')
            if provider in self.SMTP_CONFIGS:
                smtp_config = self.SMTP_CONFIGS[provider]
                self.smtp_server = smtp_config['server']
                self.smtp_port = smtp_config['port']
            else:
                self.smtp_server = config['smtp_server']
                self.smtp_port = config['smtp_port']

            self.sender_email = config['sender_email']
            self.sender_password = config['sender_password']
            self.receiver_email = config.get('receiver_email', self.sender_email)
            self.enabled = True
        else:
            self.enabled = False
            print(f"⚠️  Email config not found: {self.config_file}")
            print("   Email notifications disabled. Create config to enable.")

    def send_email(self, subject, body, html=False):
        """发送邮件"""
        if not self.enabled:
            print(f"📧 Email notification (disabled): {subject}")
            return False

        try:
            # 创建邮件
            msg = MIMEMultipart('alternative')
            msg['Subject'] = subject
            msg['From'] = self.sender_email
            msg['To'] = self.receiver_email

            # 添加正文
            if html:
                msg.attach(MIMEText(body, 'html'))
            else:
                msg.attach(MIMEText(body, 'plain'))

            # 连接SMTP服务器并发送
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.sender_email, self.sender_password)
                server.send_message(msg)

            print(f"✅ Email sent: {subject}")
            return True

        except Exception as e:
            print(f"❌ Failed to send email: {e}")
            return False

    def notify_experiment_complete(self, exp_name, stats):
        """通知实验完成"""
        subject = f"🎉 Experiment Complete: {exp_name}"

        body = f"""
实验完成通知
{'='*60}

实验名称: {exp_name}
完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

实验统计:
{'-'*60}
"""
        for key, value in stats.items():
            body += f"  {key}: {value}\n"

        body += f"""
{'-'*60}

详细结果请查看服务器:
  路径: {os.getcwd()}

祝实验成功！
"""

        self.send_email(subject, body)

    def notify_experiment_failed(self, exp_name, error_msg):
        """通知实验失败"""
        subject = f"❌ Experiment Failed: {exp_name}"

        body = f"""
实验失败通知
{'='*60}

实验名称: {exp_name}
失败时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

错误信息:
{'-'*60}
{error_msg}
{'-'*60}

请检查服务器日志获取详细信息。

路径: {os.getcwd()}
"""

        self.send_email(subject, body)


def create_sample_config():
    """创建示例配置文件"""
    sample_config = {
        "provider": "gmail",
        "sender_email": "your-email@gmail.com",
        "sender_password": "your-app-password",
        "receiver_email": "receiver@example.com",
        "_comment_1": "For Gmail: Use App Password (not your regular password)",
        "_comment_2": "Generate at: https://myaccount.google.com/apppasswords",
        "_comment_3": "Supported providers: gmail, qq, 163, outlook, sina, or use 'custom'",
        "_comment_4": "For custom provider, add smtp_server and smtp_port fields"
    }

    with open('email_config.json.example', 'w') as f:
        json.dump(sample_config, f, indent=2)

    print("✅ Created email_config.json.example")
    print("   Copy to email_config.json and fill in your details")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Email Notification System')
    parser.add_argument('--create-config', action='store_true', help='Create sample config')
    parser.add_argument('--test', action='store_true', help='Send test email')
    parser.add_argument('--exp-name', default='Test Experiment', help='Experiment name for test')

    args = parser.parse_args()

    if args.create_config:
        create_sample_config()
    elif args.test:
        notifier = EmailNotifier()
        stats = {
            'Total Runs': 15,
            'Completed': 15,
            'Failed': 0,
            'Total Time': '11 hours',
        }
        notifier.notify_experiment_complete(args.exp_name, stats)
    else:
        parser.print_help()
