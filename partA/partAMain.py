import os
import sys

currentDir = os.path.dirname(os.path.abspath(__file__))
projectRoot = os.path.abspath(os.path.join(currentDir, ".."))
os.chdir(projectRoot)

for p in [currentDir, projectRoot]:
    if p not in sys.path:
        sys.path.insert(0, p)

from partAHelper import PartAOrchestrator


class PartAMain:
    def __init__(self):
        self.orchestrator = PartAOrchestrator()

    def run(self):
        return self.orchestrator.runAllTasks()


def run():
    app = PartAMain()
    return app.run()


if __name__ == "__main__":
    run()
