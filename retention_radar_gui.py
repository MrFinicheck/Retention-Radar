import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from retention_radar_core import RetentionRadarCore
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')


class LoginWindow:
    def __init__(self):
        self.login_root = tk.Tk()
        self.login_root.title("Retention Radar - Вход")
        self.login_root.geometry("400x500")
        self.login_root.configure(bg='#1e1e2f')
        self.login_root.resizable(False, False)
        
        self.login_root.update_idletasks()
        x = (self.login_root.winfo_screenwidth() // 2) - 200
        y = (self.login_root.winfo_screenheight() // 2) - 250
        self.login_root.geometry(f'400x500+{x}+{y}')
        
        self.create_login_widgets()
        self.login_root.mainloop()
    
    def create_login_widgets(self):
        title = tk.Label(self.login_root, text="Retention Radar", 
                        font=('Segoe UI', 22, 'bold'), bg='#1e1e2f', fg='#ffffff')
        title.pack(pady=40)
        
        subtitle = tk.Label(self.login_root, text="Система прогнозирования оттока клиентов",
                           font=('Segoe UI', 10), bg='#1e1e2f', fg='#8888aa')
        subtitle.pack(pady=(0, 40))
        
        frame = tk.Frame(self.login_root, bg='#1e1e2f')
        frame.pack(pady=20)
        
        tk.Label(frame, text="Логин", font=('Segoe UI', 11), bg='#1e1e2f', fg='#ccccdd').pack(anchor='w')
        self.username_entry = tk.Entry(frame, font=('Segoe UI', 12), width=25, bg='#2a2a3f', fg='white',
                                       insertbackground='white', relief='flat')
        self.username_entry.pack(pady=(5, 15))
        
        tk.Label(frame, text="Пароль", font=('Segoe UI', 11), bg='#1e1e2f', fg='#ccccdd').pack(anchor='w')
        self.password_entry = tk.Entry(frame, font=('Segoe UI', 12), width=25, bg='#2a2a3f', fg='white',
                                       insertbackground='white', relief='flat', show='•')
        self.password_entry.pack(pady=(5, 20))
        
        login_btn = tk.Button(frame, text="ВОЙТИ", font=('Segoe UI', 12, 'bold'),
                             bg='#2E86AB', fg='white', width=20, height=1,
                             relief='flat', cursor='hand2', command=self.check_login)
        login_btn.pack(pady=10)
        
        guest_btn = tk.Button(frame, text="Войти как гость", font=('Segoe UI', 10),
                             bg='#3a3a55', fg='#aaaacc', width=20,
                             relief='flat', cursor='hand2',
                             command=lambda: self.check_login(guest=True))
        guest_btn.pack(pady=5)
        
        footer = tk.Label(self.login_root, text="Retention Radar v2.0",
                         font=('Segoe UI', 8), bg='#1e1e2f', fg='#555577')
        footer.pack(side='bottom', pady=20)
        
        self.username_entry.bind('<Return>', lambda e: self.check_login())
        self.password_entry.bind('<Return>', lambda e: self.check_login())
    
    def check_login(self, guest=False):
        if guest:
            self.login_root.destroy()
            root = tk.Tk()
            app = RetentionRadarGUI(root, user="Гость")
            root.mainloop()
        else:
            username = self.username_entry.get()
            password = self.password_entry.get()
            if username and password:
                self.login_root.destroy()
                root = tk.Tk()
                app = RetentionRadarGUI(root, user=username)
                root.mainloop()
            else:
                messagebox.showwarning("Ошибка", "Введите логин и пароль")


class RetentionRadarGUI:
    def __init__(self, root, user="Пользователь"):
        self.root = root
        self.user = user
        self.root.title("Retention Radar - Прогнозирование оттока клиентов")
        self.root.geometry("1100x800")
        self.root.configure(bg='#1e1e2f')
        self.root.minsize(900, 700)
        
        # Ядро программы
        self.core = RetentionRadarCore()
        
        # Цвета
        self.bg_color = '#1e1e2f'
        self.accent_color = '#2E86AB'
        self.success_color = '#6A994E'
        self.warning_color = '#F18F01'
        self.error_color = '#C73E1D'
        
        self.create_menu()
        self.create_widgets()
        
        self.log(f"Добро пожаловать, {user}!")
        self.log("Retention Radar готов к работе")
        self.log("Начните с загрузки CSV-файла с историей клиентов")
    
    def create_menu(self):
        menubar = tk.Menu(self.root, bg='#2a2a3f', fg='white')
        
        file_menu = tk.Menu(menubar, tearoff=0, bg='#2a2a3f', fg='white')
        file_menu.add_command(label="Загрузить данные", command=self.load_data)
        file_menu.add_command(label="Сохранить модель", command=self.save_model)
        file_menu.add_command(label="Загрузить модель", command=self.load_model)
        file_menu.add_separator()
        file_menu.add_command(label="Выход", command=self.quit_app)
        menubar.add_cascade(label="Файл", menu=file_menu)
        
        model_menu = tk.Menu(menubar, tearoff=0, bg='#2a2a3f', fg='white')
        model_menu.add_command(label="Обучить модель", command=self.train_model)
        model_menu.add_command(label="Прогноз для новых клиентов", command=self.predict_new)
        model_menu.add_command(label="Сохранить отчёт", command=self.save_report)
        menubar.add_cascade(label="Модель", menu=model_menu)
        
        help_menu = tk.Menu(menubar, tearoff=0, bg='#2a2a3f', fg='white')
        help_menu.add_command(label="Инструкция", command=self.show_help)
        help_menu.add_command(label="О программе", command=self.show_about)
        menubar.add_cascade(label="Справка", menu=help_menu)
        
        self.root.config(menu=menubar)
    
    def create_widgets(self):
        # Верхняя панель
        header_frame = tk.Frame(self.root, bg=self.accent_color, height=60)
        header_frame.pack(fill='x')
        header_frame.pack_propagate(False)
        
        welcome_label = tk.Label(header_frame, text=f"Retention Radar", 
                                 font=('Segoe UI', 16, 'bold'), bg=self.accent_color, fg='white')
        welcome_label.pack(side='left', padx=20, pady=15)
        
        user_label = tk.Label(header_frame, text=f"Пользователь: {self.user}",
                              font=('Segoe UI', 10), bg=self.accent_color, fg='#ddeeff')
        user_label.pack(side='right', padx=20, pady=15)
        
        # Основной контейнер
        main_container = tk.Frame(self.root, bg=self.bg_color)
        main_container.pack(fill='both', expand=True, padx=20, pady=15)
        
        # Левая панель
        left_panel = tk.Frame(main_container, bg='#2a2a3f', width=250)
        left_panel.pack(side='left', fill='y', padx=(0, 15))
        left_panel.pack_propagate(False)
        
        self.create_button(left_panel, "ЗАГРУЗИТЬ CSV", self.load_data, 0, self.accent_color)
        self.create_button(left_panel, "ОБУЧИТЬ МОДЕЛЬ", self.train_model, 1, self.success_color)
        self.create_button(left_panel, "ПРОГНОЗ ДЛЯ НОВЫХ", self.predict_new, 2, self.warning_color)
        self.create_button(left_panel, "СОХРАНИТЬ МОДЕЛЬ", self.save_model, 3, '#5a5a8a')
        self.create_button(left_panel, "ЗАГРУЗИТЬ МОДЕЛЬ", self.load_model, 4, '#5a5a8a')
        self.create_button(left_panel, "СОХРАНИТЬ ОТЧЁТ", self.save_report, 5, self.success_color)
        
        exit_btn = tk.Button(left_panel, text="ВЫХОД", font=('Segoe UI', 11, 'bold'),
                            bg=self.error_color, fg='white', height=2,
                            relief='flat', cursor='hand2', command=self.quit_app)
        exit_btn.pack(side='bottom', padx=20, pady=(0, 20), fill='x')
        
        # Правая панель
        right_panel = tk.Frame(main_container, bg=self.bg_color)
        right_panel.pack(side='left', fill='both', expand=True)
        
        # Статус бар
        self.status_bar = tk.Label(self.root, text="Система готова", 
                                   font=('Segoe UI', 9), bg='#2a2a3f', fg='#88aaff', anchor='w')
        self.status_bar.pack(side='bottom', fill='x')
        
        # Текстовая область
        text_frame = tk.Frame(right_panel, bg=self.bg_color)
        text_frame.pack(fill='both', expand=True, pady=(0, 10))
        
        self.text_output = tk.Text(text_frame, wrap=tk.WORD, height=12, 
                                   bg='#0f0f1a', fg='#ccddff',
                                   font=('Consolas', 10), relief='flat',
                                   insertbackground='white')
        scrollbar = tk.Scrollbar(text_frame, command=self.text_output.yview)
        self.text_output.config(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.text_output.pack(side='left', fill='both', expand=True)
        
        # Прогресс бар
        self.progress_frame = tk.Frame(right_panel, bg=self.bg_color)
        self.progress_label = tk.Label(self.progress_frame, text="", bg=self.bg_color, fg=self.accent_color)
        self.progress_label.pack()
        self.progress_bar = ttk.Progressbar(self.progress_frame, mode='indeterminate', length=300)
        
        # Фрейм для графиков
        self.frame_plot = tk.Frame(right_panel, bg=self.bg_color)
        self.frame_plot.pack(fill='both', expand=True)
    
    def create_button(self, parent, text, command, row, color):
        btn = tk.Button(parent, text=text, font=('Segoe UI', 10, 'bold'),
                       bg=color, fg='white', height=2,
                       relief='flat', cursor='hand2', command=command)
        btn.pack(padx=20, pady=8, fill='x')
        return btn
    
    def log(self, message):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.text_output.insert(tk.END, f"[{timestamp}] {message}\n")
        self.text_output.see(tk.END)
        self.root.update()
    
    def start_progress(self, text="Загрузка..."):
        self.progress_label.config(text=text)
        self.progress_bar.pack(pady=5)
        self.progress_bar.start(10)
        self.root.update()
    
    def stop_progress(self):
        self.progress_bar.stop()
        self.progress_bar.pack_forget()
        self.progress_label.config(text="")
        self.root.update()
    
    def load_data(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        self.start_progress("Загрузка данных...")
        success = self.core.load_data(file_path, callback=self.log)
        self.stop_progress()
        if success:
            self.status_bar.config(text="Данные загружены")
    
    def train_model(self):
        self.start_progress("Обучение модели...")
        result = self.core.train_model(callback=self.log)
        self.stop_progress()
        
        if result and isinstance(result, dict):
            self.status_bar.config(text=f"Модель обучена. Точность: {result['accuracy']*100:.1f}%")
            self.plot_results(result['y_true'], result['y_pred'], 
                            result['feature_importance'], result['feature_names'])
    
    def plot_results(self, y_true, y_pred, feature_importance, feature_names):
        # Очистка
        for widget in self.frame_plot.winfo_children():
            widget.destroy()
        
        # Матрица ошибок
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_true, y_pred)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        
        # Матрица ошибок
        im = ax1.imshow(cm, interpolation='nearest', cmap='Blues')
        ax1.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Predicted')
        ax1.set_ylabel('Actual')
        ax1.set_xticks([0, 1])
        ax1.set_yticks([0, 1])
        ax1.set_xticklabels(['Stayed', 'Churned'])
        ax1.set_yticklabels(['Stayed', 'Churned'])
        
        for i in range(2):
            for j in range(2):
                ax1.text(j, i, cm[i, j], ha='center', va='center', fontsize=16, fontweight='bold')
        
        # Важность признаков
        indices = np.argsort(feature_importance)[::-1][:8]
        ax2.barh(range(len(indices)), feature_importance[indices], align='center', color=self.accent_color)
        ax2.set_yticks(range(len(indices)))
        ax2.set_yticklabels([feature_names[i] for i in indices])
        ax2.invert_yaxis()
        ax2.set_xlabel('Importance')
        ax2.set_title('Top-8 Feature Importance', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=self.frame_plot)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
    
    def save_model(self):
        file_path = filedialog.asksaveasfilename(defaultextension=".pkl", filetypes=[("Pickle files", "*.pkl")])
        if file_path:
            self.core.save_model(file_path, callback=self.log)
    
    def load_model(self):
        file_path = filedialog.askopenfilename(filetypes=[("Pickle files", "*.pkl")])
        if file_path:
            self.core.load_model(file_path, callback=self.log)
            self.status_bar.config(text="Модель загружена")
    
    def predict_new(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        self.start_progress("Прогнозирование...")
        result = self.core.predict(file_path, callback=self.log)
        self.stop_progress()
        if result is not None:
            self.status_bar.config(text="Прогноз выполнен")
    
    def save_report(self):
        file_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if file_path:
            self.core.save_report(file_path, callback=self.log)
    
    def show_help(self):
        help_text = """RETENTION RADAR - ИНСТРУКЦИЯ

1. Загрузите данные (CSV с колонкой 'churn')
2. Обучите модель
3. Загрузите новых клиентов для прогноза
4. Сохраните отчёт с результатами"""
        messagebox.showinfo("Инструкция", help_text)
    
    def show_about(self):
        about_text = """Retention Radar v2.0

Система прогнозирования оттока клиентов
на основе машинного обучения.

Python | Scikit-learn | Pandas | Tkinter"""
        messagebox.showinfo("О программе", about_text)
    
    def quit_app(self):
        if messagebox.askyesno("Выход", "Вы уверены?"):
            self.root.destroy()


if __name__ == "__main__":
    login = LoginWindow()
