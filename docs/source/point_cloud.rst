Point cloud experiments
=======================

The point cloud team adapted the ExquisiteNetV2 workflow to classify
3D objects in ModelNet40. The :doc:`team walkthrough <point_cloud_history>`
shows how they adapted the seed, evaluator and training jobs for Point
Transformers and PointNet++. It includes the original code screenshots.

What is available today?
------------------------

The checkout includes ``sota/Point-Transformers/train_cls.py``,
``train_partseg.py`` and an experimental ``src/cfg/constants_point_cloud.py``.
The active configuration selects Titanic. The team's separate PointNet++
training directory is absent. Treat the classification integration as
experimental until you can trace a particular variant to its score.

Check the classification path
-----------------------------

#. **Data and configuration.** Compare ``config/cls.yaml`` under
   ``sota/Point-Transformers/`` with the point cloud constants. The
   classifier passes ``constants.DATA_PATH`` to the ModelNet loader.
   That configuration still points to ``data/titanic`` and names Titanic
   prompt groups. Check the ModelNet40 directory and prompts before a run.
#. **Which model ran?** The intended seed is ``models/Menghao/model.py``.
   The trainer builds a path from ``model.file`` but loads
   ``PointTransformerCls`` from ``models.<model.name>.model``.
   Changing the filename alone does not select that file for import.
   Verify the imported module's path and a known change in the variant
   before comparing results. Check for an existing ``best_model.pth``
   in the run directory as well.
#. **Which score was collected?** The trainer writes best instance
   accuracy, parameter count, best class accuracy and best epoch to
   ``<id>_results.txt``. The runner reads ``<gene_id>_results.csv``.
   Match the ID and extension, then verify that the first two values
   preserve the configured objectives of maximizing accuracy and
   minimizing parameter count.

See :doc:`seed_algorithms` for the evaluator contract. Validate a seed
and a distinct variant before starting an evolutionary run.
