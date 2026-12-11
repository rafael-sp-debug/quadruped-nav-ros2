"""The robot's contacts must be frictionless after the URDF -> SDF conversion (it drops the URDF's mu1/mu2)."""
import xml.etree.ElementTree as ET

from qnav_sim.sdf_tools import frictionless_contacts

SDF = """<?xml version="1.0"?><sdf version="1.8"><model name="robot"><link name="base_footprint">
<collision name="foot"><geometry><sphere><radius>0.02</radius></sphere></geometry></collision>
<collision name="trunk"><geometry><box><size>0.5 0.2 0.1</size></box></geometry>
  <surface><friction><ode><mu>1</mu><mu2>1</mu2></ode></friction></surface></collision>
</link></model></sdf>"""


def test_every_collision_gets_zero_friction():
    root = ET.fromstring(frictionless_contacts(SDF).split("?>", 1)[1])
    cols = list(root.iter("collision"))
    assert len(cols) == 2
    for c in cols:
        surfaces = c.findall("surface")
        assert len(surfaces) == 1                       # an existing surface is replaced, not duplicated
        fr = surfaces[0].find("friction")
        assert fr.find("ode/mu").text == "0" and fr.find("ode/mu2").text == "0"
        assert fr.find("torsional/coefficient").text == "0"


def test_other_content_is_kept():
    root = ET.fromstring(frictionless_contacts(SDF).split("?>", 1)[1])
    assert root.find("model/link/collision/geometry/sphere/radius").text == "0.02"
