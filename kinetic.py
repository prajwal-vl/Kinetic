import argparse
from collections import deque
import json
import numpy as np
import torch
from torch import nn

WINDOW, FEATURES = 30, 8
LABELS = {"exercise": ["standing", "squat", "lunge"],
          "posture": ["needs_review", "acceptable"],
          "phase": ["standing", "descending", "bottom", "ascending"]}

def angle(a,b,c):
    # Calculate the angle between two limb vectors.
    u,v = a-b,c-b
    norm = np.linalg.norm(u)*np.linalg.norm(v)
    if norm < 1e-8:
        raise ValueError("Invalid joint")
    return np.degrees(np.arccos(np.clip(np.dot(u,v)/norm,-1,1)))

def features(points):
    # COCO joint indices; normalize angles to [0,1].
    triples = [(11,13,15),(12,14,16),(5,11,13),(6,12,14),
               (5,7,9),(6,8,10),(7,5,11),(8,6,12)]
    return np.array([angle(points[a],points[b],points[c])/180
                     for a,b,c in triples],dtype=np.float32)

class ExerciseLSTM(nn.Module):
    # Karan: classify an exercise using a temporal sequence.
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(FEATURES,32,batch_first=True)
        self.head = nn.Linear(32,3)
    def forward(self,x):
        return self.head(self.lstm(x)[0][:,-1])

class PostureMLP(nn.Module):
    # Shreya: classify the latest posture using joint angles.
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEATURES,32),nn.ReLU(),
                                 nn.Linear(32,16),nn.ReLU(),nn.Linear(16,2))
    def forward(self,x):
        return self.net(x[:,-1])

class PhaseCNN(nn.Module):
    # Allan: learn local temporal movement patterns.
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(FEATURES,32,3,padding=1),
                                 nn.ReLU(),nn.Conv1d(32,32,3,padding=1),nn.ReLU())
        self.head = nn.Linear(32,4)
    def forward(self,x):
        return self.head(self.net(x.transpose(1,2))[:,:,-1])

class MovementAutoencoder(nn.Module):
    # Prajwal S Hanagragi: reconstruct normal movement windows.
    def __init__(self):
        super().__init__()
        n = WINDOW*FEATURES
        self.encoder = nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,16))
        self.decoder = nn.Sequential(nn.Linear(16,64),nn.ReLU(),nn.Linear(64,n),nn.Sigmoid())
    def forward(self,x):
        return self.decoder(self.encoder(x.flatten(1))).reshape_as(x)

MODELS = {"exercise":ExerciseLSTM,"posture":PostureMLP,
          "phase":PhaseCNN,"anomaly":MovementAutoencoder}

def train(args):
    # Use participant-separated training and validation sets.
    torch.manual_seed(42)
    anomaly = args.task == "anomaly"
    with np.load(args.data,allow_pickle=False) as d:
        x,v = [torch.tensor(d[k],dtype=torch.float32) for k in ("x_train","x_val")]
        for a in (x,v):
            if a.ndim!=3 or a.shape[1:]!=(WINDOW,FEATURES) or not len(a):
                raise ValueError("Expected [N,30,8]")
            if not torch.isfinite(a).all() or a.min()<0 or a.max()>1:
                raise ValueError("Expected finite normalized angles")
        y,vy = (x,v) if anomaly else [torch.tensor(d[k],dtype=torch.long) for k in ("y_train","y_val")]
    model=MODELS[args.task]()
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    criterion=nn.MSELoss() if anomaly else nn.CrossEntropyLoss()
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x,y),batch_size=32,shuffle=True)
    for epoch in range(args.epochs):
        model.train()
        for batch,target in loader:
            opt.zero_grad()
            loss=criterion(model(batch),target)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred=model(v)
            print(f"epoch {epoch+1}: validation loss {criterion(pred,vy).item():.4f}")
    checkpoint={"task":args.task,"state":model.state_dict()}
    if anomaly:
        # Validation samples must be normal movements.
        checkpoint["threshold"]=float(torch.quantile((pred-v).square().mean((1,2)),.95))
    torch.save(checkpoint,args.output)

@torch.inference_mode()
def assess(window,models):
    x=torch.tensor(np.asarray(window),dtype=torch.float32).unsqueeze(0)
    result={}
    for task,(model,ckpt) in models.items():
        pred=model(x)
        if task=="anomaly":
            error=(pred-x).square().mean().item()
            result[task]={"error":error,"review":error>ckpt["threshold"]}
        else:
            p=pred.softmax(1)[0]
            result[task]={"label":LABELS[task][int(p.argmax())],"confidence":float(p.max())}
    return result

def webcam(args):
    # Prajwal V L: pretrained neural pose estimation.
    import cv2
    from ultralytics import YOLO
    pose=YOLO("yolo11n-pose.pt")
    models={}
    for path in args.weights:
        ckpt=torch.load(path,map_location="cpu",weights_only=True)
        task=ckpt["task"]
        model=MODELS[task]()
        model.load_state_dict(ckpt["state"])
        models[task]=(model.eval(),ckpt)
    window=deque(maxlen=WINDOW)
    cap=cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            raise RuntimeError("Cannot open camera")
        while True:
            ok,frame=cap.read()
            if not ok:
                break
            prediction=pose(frame,verbose=False)[0]
            kp=prediction.keypoints
            feedback={"status":"one visible person required"}
            if kp is not None and len(kp.xy)==1 and kp.conf is not None and bool((kp.conf[0,5:17]>=.5).all()):
                try:
                    f=features(kp.xy[0].cpu().numpy())
                    window.append(f)
                    feedback={"status":"tracking","knee_angles_deg":(f[:2]*180).tolist()}
                    if len(window)==WINDOW:
                        feedback.update(assess(window,models))
                except ValueError:
                    window.clear()
            else:
                window.clear()
            # JSON output is a proposed interface for future VR integration.
            print(json.dumps(feedback),flush=True)
            cv2.imshow("Kinetic",prediction.plot())
            if cv2.waitKey(1)&255==ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train")
    t.add_argument("task",choices=MODELS)
    t.add_argument("data")
    t.add_argument("output")
    t.add_argument("--epochs",type=int,default=20)
    w=sub.add_parser("webcam")
    w.add_argument("--camera",type=int,default=0)
    w.add_argument("--weights",nargs="*",default=[])
    args=p.parse_args()
    if args.command=="train":
        if args.epochs<1:
            p.error("epochs must be positive")
        train(args)
    else:
        webcam(args)

if __name__=="__main__":
    main()
