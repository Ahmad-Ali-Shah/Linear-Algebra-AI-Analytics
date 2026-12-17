import os
import sys

currentDir = os.path.dirname(os.path.abspath(__file__))
subpartsDir = os.path.join(currentDir, "subparts")
projectRoot = os.path.abspath(os.path.join(currentDir, ".."))

for p in [subpartsDir, currentDir, projectRoot]:
    if p not in sys.path:
        sys.path.insert(0, p)


class TaskB0Runner:
    def execute(self):
        print("\n" + "=" * 60)
        import task_b0 as b0
        return b0


class TaskB1Runner:
    def execute(self):
        print("\n" + "=" * 60)
        import task_b1 as b1
        return b1


class TaskB2Runner:
    def execute(self):
        print("\n" + "=" * 60)
        import task_b2 as b2
        return b2


class TaskB3Runner:
    def execute(self):
        print("\n" + "=" * 60)
        import task_b3 as b3
        return b3


class TaskB4Runner:
    def execute(self):
        print("\n" + "=" * 60)
        import task_b4 as b4
        return b4


class TaskB5Runner:
    def execute(self):
        print("\n" + "=" * 60)
        import task_b5 as b5
        return b5


class TaskB6Runner:
    def execute(self):
        print("\n" + "=" * 60)
        import task_b6 as b6
        return b6


class PartBOrchestrator:
    def __init__(self):
        self.taskB0 = TaskB0Runner()
        self.taskB1 = TaskB1Runner()
        self.taskB2 = TaskB2Runner()
        self.taskB3 = TaskB3Runner()
        self.taskB4 = TaskB4Runner()
        self.taskB5 = TaskB5Runner()
        self.taskB6 = TaskB6Runner()

    def runAllTasks(self):
        print("PART B: SCOUTING WITH THE RAYLEIGH QUOTIENT PIPELINE")
        m0 = self.taskB0.execute()
        m1 = self.taskB1.execute()
        m2 = self.taskB2.execute()
        m3 = self.taskB3.execute()
        m4 = self.taskB4.execute()
        m5 = self.taskB5.execute()
        m6 = self.taskB6.execute()
        print("\n" + "=" * 60)
        print("ALL PART B TASKS (B.0 TO B.6) COMPLETED SUCCESSFULLY")
        print("=" * 60)
        return {
            "task_b0": m0,
            "task_b1": m1,
            "task_b2": m2,
            "task_b3": m3,
            "task_b4": m4,
            "task_b5": m5,
            "task_b6": m6
        }
