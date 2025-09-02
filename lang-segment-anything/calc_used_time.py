import time
from functools import wraps

def timing_decorator(func=None, *, print_result=True, name=None):
    """统计函数执行时间的装饰器"""
    if func is None:
        return lambda f: timing_decorator(f, print_result=print_result, name=name)
    
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        
        display_name = name or func.__name__
        if print_result:
            print(f"{display_name} 运行时间: {elapsed_time:.6f} 秒")
        
        return result
    
    return wrapper

class timing_context:
    """统计代码块执行时间的上下文管理器"""
    def __init__(self, print_result=True, name="代码块"):
        self.print_result = print_result
        self.name = name
        self.start_time = None
        self.elapsed_time = None
    
    def __enter__(self):
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        end_time = time.perf_counter()
        self.elapsed_time = end_time - self.start_time
        if self.print_result:
            print(f"{self.name} 运行时间: {self.elapsed_time:.6f} 秒")
    
    def get_elapsed_time(self):
        """获取已记录的运行时间"""
        return self.elapsed_time