"""Local task scoring. It does not synthesize Windows mouse messages."""
from dataclasses import dataclass


@dataclass(frozen=True)
class DoubleClickRules:
    interval: float = .5
    width: int = 4
    height: int = 4

    @classmethod
    def windows(cls):
        import ctypes
        user32 = ctypes.WinDLL('user32')
        return cls(user32.GetDoubleClickTime()/1000,user32.GetSystemMetrics(36),user32.GetSystemMetrics(37))

    def matches(self,first,second):
        return (0 < second.time-first.time <= self.interval
                and abs(second.position[0]-first.position[0]) <= self.width/2
                and abs(second.position[1]-first.position[1]) <= self.height/2)


class TaskState:
    def __init__(self,screen,rules=None):
        self.screen = screen
        self.rules = rules or DoubleClickRules()
        self.reset('click')

    def reset(self,task=None):
        self.task = task or self.task
        self.target = (.75,.5) if self.task == 'drag' else (.5,.5)
        self.object = (.3,.5)
        self.drag_offset = None
        self.first_click = None
        self.successes = 0
        self.attempts = 0
        self.message = ''

    def normalized(self,position):
        return ((position[0]-self.screen.left)/self.screen.width,
                (position[1]-self.screen.top)/self.screen.height)

    def near(self,position,center,width=40,height=40):
        p = self.normalized(position)
        return abs(p[0]-center[0])*self.screen.width<=width/2 and abs(p[1]-center[1])*self.screen.height<=height/2

    def motion(self,position):
        if self.drag_offset is not None:
            p = self.normalized(position)
            self.object = (p[0]+self.drag_offset[0],p[1]+self.drag_offset[1])

    def event(self,event):
        if event.type == 'cancel':
            self.drag_offset = None
            self.first_click = None
            self.message = ''
            return
        if self.task == 'drag':
            if event.type == 'left_down':
                self.attempts += 1
                if self.near(event.position,self.object,100,80):
                    p = self.normalized(event.position)
                    self.drag_offset = (self.object[0]-p[0],self.object[1]-p[1])
                    self.message = 'Объект захвачен'
                else:
                    self.message = 'Захват вне объекта'
            elif event.type == 'left_up' and self.drag_offset is not None:
                self.motion(event.position)
                self.drag_offset = None
                center = (self.screen.left+self.object[0]*self.screen.width,
                          self.screen.top+self.object[1]*self.screen.height)
                good = self.near(center,self.target,150,150)
                self.successes += int(good)
                self.message = 'Перенесено' if good else 'Отпущено вне области'
                if good:
                    self.object = (.3,.5)
            return
        if event.type not in ('click','double_click'):
            return
        self.attempts += 1
        hit = self.near(event.position,self.target)
        if self.task == 'click':
            self.successes += int(hit)
            self.message = 'Попадание' if hit else 'Мимо'
        elif event.type == 'double_click' and hit:
            self.successes += 1
            self.first_click = None
            self.message = 'Двойное нажатие'
        elif hit and self.first_click is not None and self.rules.matches(self.first_click,event):
            self.successes += 1
            self.first_click = None
            self.message = 'Двойное нажатие'
        else:
            self.first_click = event if hit else None
            self.message = 'Первое нажатие' if hit else 'Мимо'
