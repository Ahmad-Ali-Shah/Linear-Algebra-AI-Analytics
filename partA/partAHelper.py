import os
import sys

currentDir = os.path.dirname(os.path.abspath(__file__))
subpartsDir = os.path.join(currentDir, "subparts")
projectRoot = os.path.abspath(os.path.join(currentDir, ".."))

for p in [subpartsDir, currentDir, projectRoot]:
    if p not in sys.path:
        sys.path.insert(0, p)


class Task1Runner:
    def execute(self):
        print("\n" + "=" * 60)
        import task_a1 as a1
        return a1


class Task2Runner:
    def execute(self):
        print("\n" + "=" * 60)
        import task_a2 as a2
        return a2


class Task3Runner:
    def execute(self):
        print("\n" + "=" * 60)
        import task_a3 as a3
        return a3


class Task4Runner:
    def execute(self):
        print("\n" + "=" * 60)
        import task_a4 as a4
        return a4


class Task5Runner:
    def execute(self):
        print("\n" + "=" * 60)
        import task_a5 as a5
        return a5


class Task6Runner:
    def execute(self):
        print("\n" + "=" * 60)
        import task_a6 as a6
        return a6


class PartAOrchestrator:
    def __init__(self):
        self.task1 = Task1Runner()
        self.task2 = Task2Runner()
        self.task3 = Task3Runner()
        self.task4 = Task4Runner()
        self.task5 = Task5Runner()
        self.task6 = Task6Runner()

    def runAllTasks(self):
        print("PART A: LINEAR REGRESSION PREDICTION PIPELINE")
        m1 = self.task1.execute()
        m2 = self.task2.execute()
        m3 = self.task3.execute()
        m4 = self.task4.execute()
        m5 = self.task5.execute()
        m6 = self.task6.execute()
        print("\n" + "=" * 60)
        print("ALL PART A TASKS (A.1 TO A.6) COMPLETED SUCCESSFULLY")
        print("=" * 60)
        return {
            "task_a1": m1,
            "task_a2": m2,
            "task_a3": m3,
            "task_a4": m4,
            "task_a5": m5,
            "task_a6": m6
        }
