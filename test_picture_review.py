"""Full-picture recovery, non-actionable final preview and independent menu votes."""
from unittest.mock import patch
import numpy as np
from decision.menu import MenuAdvice
from reader import Reader
from recognition.pictures import (outline_marks, picture_count, largest_targets,
                                  picture_detail, inspect_pictures, pose_search)
from game_rules import ITEMS
from item_fingerprint import locate


def test_receipts():
    assert [picture_count(k) for k in (None,2006,14002,15003,16001,2601,5004)] == [0,6,1,1,1,0,0]
    t=dict(x=9,y=0,w=3,h=4,q="S")
    assert outline_marks([], [t], 1)==[t] and not outline_marks([t],[t],1)
    assert largest_targets([t,dict(t,w=2)])==[t]
    assert picture_detail([t],1,[])=="轮廓 1/1 · 物品 0/1"
    assert picture_detail([t],1,[t])=="轮廓 1/1 · 物品 1/1"
    j=next(i for i,row in enumerate(ITEMS) if row[0]=="S" and tuple(row[2:4])==(3,4))
    grid=np.zeros((300,360,3),np.uint8)
    report=[]
    assert inspect_pictures(grid,[t],{},report)=={} and report[0]["reason"]=="rim"
    with patch("recognition.overlays.rim_ok",return_value=True), \
         patch("item_fingerprint.similarities",return_value=None), \
         patch("item_fingerprint.live_pose",return_value=(j,.9,.25)):
        report=[]
        assert inspect_pictures(grid,[t],{},report)[locate(t)][0]==j
        assert report[0]["reason"]=="hit"
    tile=np.arange(120*90*3,dtype=np.uint8).reshape(120,90,3)
    ids=np.array([i for i,row in enumerate(ITEMS) if row[0]=="S" and tuple(row[2:4])==(3,4)])
    eye=np.eye(len(ids))
    with patch("item_fingerprint.catalog_bank",return_value=(ids,eye,eye)), \
         patch("item_fingerprint.catalog_peers",return_value={i:ids!=i for i in ids}), \
         patch("item_fingerprint.catalog_features") as features:
        features.return_value=eye[:1],eye[:1]
        assert pose_search(tile,t,{})[0]==j
        assert not pose_search(tile,dict(t,c="wrong"),{})
        features.return_value=eye[:1],eye[1:2]
        assert not pose_search(tile,t,{})


def test_preview():
    r=Reader()
    r.phase="bid"
    r.room=True
    r.venue=r.bank.room
    r.lastRound=2
    r.issue=None
    r.preview_bid(dict(q=[1,2,3,4]),10)
    r.audit={"unstable_grid":True}
    view=dict(mode="wait",cap=999,bid=True,currentPrice=999)
    r.preview_bid(view,12)
    assert view["previewValue"]["values"]==[1,2,3,4] and view["readOnly"]
    assert not {"q","cap","bid","currentPrice"}.intersection(view)
    for rnd,stamp in ((2,16),(3,12)):
        r.lastRound=rnd
        x=dict(mode="wait")
        r.preview_bid(x,stamp)
        assert "previewValue" not in x


def test_purchase():
    advice=MenuAdvice()
    def run(n,secs=14,key=1):
        v=dict(phase="buy",round=1,menuSeconds=secs,cards=[
            dict(slot=1,name="a",fee=6000,gain=0,batchCaps=[8000,18000]*(n//2)),
            dict(slot=2,name="b",fee=6000,gain=0,batchCaps=[0]*n)])
        return advice.apply(v,key,1)
    assert all("slot" not in run(6) for _ in range(5))
    assert run(8)["slot"]==1
    assert "slot" not in run(8,key=2)
    assert run(8,3,key=2)["slot"]==1
    assert "slot" not in run(8,0,key=2)


if __name__=="__main__":
    test_receipts()
    test_preview()
    test_purchase()
    print("PASS full picture review, bid continuity and menu confirmation")
