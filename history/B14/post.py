from pathlib import Path
import time,runpy,datetime
p=Path('B14')
def wait(k,num,root='weights'):
    while len(list((p/root).glob('*.'+k+'.pt')))<num:
        time.sleep(10)
    print(k,num,root,datetime.datetime.now(),flush=True)
wait('512',10)
runpy.run_path('B14/early.py',run_name='__main__')
wait('6400',114)
for name in ['score','verify','decide']:
    print(name,datetime.datetime.now(),flush=True)
    runpy.run_path('B14/'+name+'.py',run_name='__main__')
wait('6400',6,'supplement')
runpy.run_path('B14/visual.py',run_name='__main__')
