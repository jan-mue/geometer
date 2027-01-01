Ray tracing with projective geometry
====================================

.. image:: raytracer.png
   :alt: A red cube and a reflective blue sphere casting shadows on a gray floor

Download :download:`raytracer.py` and run it in a directory where you want
to save ``out.png``. The example uses Pillow to write the image::

   python -m pip install geometer pillow
   python raytracer.py

From lines to rays
------------------

Each pixel center on the image plane joins the camera to form a line.
The line alone does not distinguish an object in front of the camera from
one behind it. To order the intersections, use the cross ratio
:math:`(O, I; P, T)`, where :math:`O` is the ray origin, :math:`I` its
point at infinity, :math:`P` a candidate intersection, and :math:`T` the
target. This assigns zero to the origin and one to the target.

The smallest positive value gives the first visible surface. For a shadow
ray the target is the light, so only values between zero and one can cast
a shadow. A small tolerance excludes the surface the ray starts on.

Reflection and lighting
-----------------------

A polygon supplies its supporting plane. For a quadric, the tangent plane
depends on the intersection point. Reflecting a finite point beyond the
intersection in that plane gives a target for the next ray. The ratio of
the light's distance from the plane to its distance from the intersection
gives the cosine used for diffuse lighting.

The example processes pixels in batches. To experiment with the scene,
edit the objects, lights and materials at the end of the script. Set
``max_depth=1`` to see the scene without reflections.

.. literalinclude:: raytracer.py
   :language: python
